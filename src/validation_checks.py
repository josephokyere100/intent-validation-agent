"""The rule-based validation checks and the answer key.

    capacity_check(intent, network)          can the slice support the target? (capacity tool)
    check_rule(rule, intent, policies)       does the intent break one operator policy or 3GPP rule?
    correct_decision(intent, network, ...)   the correct decision for a correctly read intent (answer key)

The checks work on a flat intent, a dict with these keys (missing values are None):
    requester, received, slice, kpi, five_qi, five_qi_stated, action, condition, target, baseline, change,
    time_window
where kpi is the metric (dl_throughput, ul_throughput, latency or active_ues), action is raise or lower, baseline is
the current value x of the metric and target is the requested value x'. A target on the number of users is written
as a range [0, x'].

Each rule in policies.json has a formal form {"when": {...}, "fail_if": {...}}: the rule applies when every
condition under "when" holds, and the intent breaks it when the condition under "fail_if" holds. Only the answer
key and the fixed-rules baseline read the formal form of the operator policies; the agent works from Jeff's
translation of each policy's text (policy_translator.py).
"""

import json

DELAY_CRITICAL_GBR = set(range(82, 91))      # delay-critical GBR 5QIs (3GPP TS 23.501, Table 5.7.4-1)


def load_config(policies_path, network_path):
    """(policies, network) from their JSON files."""
    with open(policies_path) as f:
        policies = json.load(f)
    with open(network_path) as f:
        network = json.load(f)
    return policies, network


def development_groups(policies):
    """Policy groups known during development (P1-P12). The fixed-rules baseline has rules for these groups only."""
    return [group for group, info in policies["families"].items() if info["split"] == "dev"]


# ---------------------------------------------------------------------------------------------------------------
# Intents

def _value(field):
    value = field["value"]
    return None if value in ("not_stated", None) else value


def intent_from_record(record):
    """The flat intent of an extractor record (intent_extractor.extract)."""
    fields = record["fields"]
    return dict(requester=record["request"].get("requester"), received=record["request"]["received"],
                slice=_value(fields["slice"]), kpi=_value(fields["kpi"]), five_qi=fields["five_qi"]["value"],
                five_qi_stated=fields["five_qi"]["source"] == "parser", action=_value(fields["action"]),
                condition=fields["condition"]["value"], target=fields["target"]["value"],
                baseline=fields["baseline"]["value"], change=fields["change"]["value"], time_window=None)


def target_value(intent):
    """The requested value (the upper end for a range), or None."""
    target = intent.get("target")
    if target is None:
        return None
    return float(target[1]) if isinstance(target, (list, tuple)) else float(target)


def target_low(intent):
    """The lower end of the requested value (the count itself for a number of users), or None."""
    target = intent.get("target")
    if target is None:
        return None
    if intent.get("kpi") == "active_ues":
        return target_value(intent)
    return float(target[0]) if isinstance(target, (list, tuple)) else float(target)


# ---------------------------------------------------------------------------------------------------------------
# Capacity tool

def capacity_check(intent, network):
    """Can the slice support the target? Returns {outcome: pass | fail | unknown, evidence: text, ...numbers}.

    throughput   target per user x current users <= slice capacity (a lower cap always passes)
    latency      target >= the lowest latency the slice can reach (a lower bound always passes)
    users        target <= the slice's maximum number of users
    """
    slice_, metric = intent.get("slice"), intent.get("kpi")
    target = target_value(intent)
    if not slice_ or not metric or target is None:
        return dict(outcome="unknown", evidence="The capacity check needs the slice, the KPI and a target value.")
    capacity, state = network["capacity"][slice_], network["state"][slice_]
    label = network["slices"][slice_]["label"]
    condition = intent.get("condition")

    if metric in ("dl_throughput", "ul_throughput"):
        link = "downlink" if metric == "dl_throughput" else "uplink"
        available = capacity["dl_mbps" if metric == "dl_throughput" else "ul_mbps"]
        users = state["active_ues"]
        if condition == "IS_LESS_THAN":
            return dict(outcome="pass", evidence=f"{label} {link}: a cap at {target:g} Mbps per user needs no extra "
                                                 f"capacity.")
        per_user = target_low(intent)
        needed = per_user * users
        fits = needed <= available + 1e-9
        return dict(outcome="pass" if fits else "fail", need=needed, available=available,
                    evidence=f"{label} {link}: {users} users x {per_user:g} Mbps = {needed:g} Mbps needed; "
                             f"{available:g} Mbps available.")

    if metric == "latency":
        floor = capacity["latency_floor_ms"]
        if condition == "IS_GREATER_THAN":
            return dict(outcome="pass", evidence=f"{label} latency: a lower bound needs no extra capacity.")
        requested = target_low(intent) if condition != "IS_WITHIN_RANGE" else target_value(intent)
        fits = requested >= floor
        return dict(outcome="pass" if fits else "fail", floor=floor,
                    evidence=f"{label} latency: target {requested:g} ms; the network can reach {floor:g} ms at best.")

    if metric == "active_ues":
        fits = target <= capacity["max_ues"]
        return dict(outcome="pass" if fits else "fail", max=capacity["max_ues"],
                    evidence=f"{label} devices: target {target:g}; the slice can serve at most "
                             f"{capacity['max_ues']}.")

    return dict(outcome="unknown", evidence=f"No capacity model for {metric}.")


# ---------------------------------------------------------------------------------------------------------------
# Operator policies and 3GPP rules

def _five_qi_type(five_qi, policies):
    if five_qi is None:
        return None
    if int(five_qi) in DELAY_CRITICAL_GBR:
        return "delay_critical_gbr"
    known = policies["five_qi"]["used"].get(str(int(five_qi)))
    return known["type"] if known else "other"


def _applies(when, intent):
    """Does every condition under "when" hold for the intent?"""
    if "slice_in" in when and intent.get("slice") not in when["slice_in"]:
        return False
    if "kpi_in" in when and intent.get("kpi") not in when["kpi_in"]:
        return False
    target, baseline = target_value(intent), intent.get("baseline")
    if "raises" in when and not (target is not None and baseline is not None
                                 and (target > baseline) == when["raises"]):
        return False
    if "lowers" in when and not (target is not None and baseline is not None
                                 and (target < baseline) == when["lowers"]):
        return False
    if "five_qi_stated" in when and bool(intent.get("five_qi_stated")) != when["five_qi_stated"]:
        return False
    return True


def _fails(fail_if, intent, policies):
    """Does the intent break the rule (the condition under "fail_if")?"""
    target, low, baseline = target_value(intent), target_low(intent), intent.get("baseline")
    if fail_if.get("always"):
        return True
    if "value_above" in fail_if:
        return target is not None and target > fail_if["value_above"]
    if "value_below" in fail_if:
        return low is not None and low < fail_if["value_below"]
    if "change_pct_above" in fail_if:
        return target is not None and bool(baseline) and (target - baseline) / baseline * 100 > fail_if["change_pct_above"]
    if "drop_pct_above" in fail_if:
        return target is not None and bool(baseline) and (baseline - target) / baseline * 100 > fail_if["drop_pct_above"]
    if "change_abs_above" in fail_if:
        return target is not None and baseline is not None and target - baseline > fail_if["change_abs_above"]
    if fail_if.get("five_qi_not_standard"):
        return intent.get("five_qi") is not None and int(intent["five_qi"]) not in policies["five_qi"]["standard"]
    if fail_if.get("latency_above_pdb"):      # TS 23.501: the packet delay budget is an upper bound on delay
        five_qi = intent.get("five_qi")
        known = policies["five_qi"]["used"].get(str(int(five_qi))) if five_qi is not None else None
        return bool(known) and target is not None and target > known["pdb_ms"]
    if "five_qi_not_type" in fail_if:
        return _five_qi_type(intent.get("five_qi"), policies) != fail_if["five_qi_not_type"]
    raise ValueError(f"unknown fail_if {fail_if}")


def check_rule(rule, intent, policies):
    """Outcome of one rule: {id, applies, outcome: pass | fail, consequence}. rule: an item of policies['clauses']
    or policies['rules_3gpp'], or a translated rule {id, formal, consequence}."""
    formal = rule["formal"]
    applies = _applies(formal.get("when", {}), intent)
    fails = applies and _fails(formal["fail_if"], intent, policies)
    return dict(id=rule["id"], applies=applies, outcome="fail" if fails else "pass",
                consequence=rule.get("consequence", "reject"))


# ---------------------------------------------------------------------------------------------------------------
# Answer key

def correct_decision(intent, network, policies):
    """The correct outcome of every check and the correct label for a correctly read intent.

    label: CLARIFY when a field is missing, REJECT when any check fails, REVIEW when only an approval policy fails
    (the dataset turns REVIEW into CLARIFY), and ACCEPT otherwise."""
    missing = [name for name in ("slice", "kpi") if not intent.get(name)]
    if intent.get("change") is None and intent.get("target") is None:
        missing.append("value")
    if not missing and intent.get("target") is None:
        missing.append("action")          # e.g. 'by 20%' with no direction: the target cannot be worked out
    checks, reasons = {}, []
    if missing:
        return dict(label="CLARIFY", reasons=["missing:" + m for m in missing], checks=checks, missing=missing)

    low, high = network["bounds"][intent["kpi"]]
    targets = intent["target"] if isinstance(intent["target"], (list, tuple)) else [intent["target"]]
    for x in targets:
        if not low <= float(x) <= high:
            reasons.append("invalid:target")

    capacity = capacity_check(intent, network)
    checks["capacity"] = capacity["outcome"]
    if capacity["outcome"] == "fail":
        reasons.append("capacity")
    for rule in policies["rules_3gpp"]:
        result = check_rule(rule, intent, policies)
        checks[rule["id"]] = result["outcome"]
        if result["outcome"] == "fail":
            reasons.append(f"3gpp:{rule['id']}")
    needs_approval = []
    for policy in policies["clauses"]:
        result = check_rule(policy, intent, policies)
        checks[policy["id"]] = result["outcome"]
        if result["outcome"] == "fail":
            (needs_approval if result["consequence"] == "review" else reasons).append(f"policy:{policy['id']}")

    label = "REJECT" if reasons else "REVIEW" if needs_approval else "ACCEPT"
    return dict(label=label, reasons=reasons + needs_approval, checks=checks, missing=[])
