"""Policy translator: an operator policy written in plain text -> a rule that code can check exactly.

    "The mMTC slice may never have more than 19 active devices."
    -> {slice: mmtc, kpi: active_ues, type: max_value, number: 19, consequence: reject}
    -> {"when": {"kpi_in": ["active_ues"], "slice_in": ["mmtc"]}, "fail_if": {"value_above": 19}}

Who does what
- Jeff answers four choice questions about meaning: which slice, which metric, what kind of limit, and what happens
  when the policy is broken (reject, or approval needed).
- Code reads the number ("19", "2.6 Mbps", "50%").
- When Jeff is unsure (any answer below the confidence threshold, or no number found when the limit needs one),
  the operator confirms the translation.

Each policy is translated once, before any intent is validated, and kept in the agent's rule memory. Every intent
is then checked against these rules in code (validation_checks.check_rule), so no model ever compares numbers.
"""

import re

import jeff_client as jc

MIN_CONFIDENCE = 0.5

SLICE_OPTIONS = {"embb": "eMBB: mobile broadband, video, eMBB users",
                 "urllc": "URLLC: critical, low-latency control traffic",
                 "mmtc": "mMTC: IoT sensors, meters, many small devices",
                 "any": "Every slice, or no particular slice"}
METRIC_OPTIONS = {"dl_throughput": "Downlink throughput only",
                  "ul_throughput": "Uplink throughput only",
                  "throughput": "Throughput in general, downlink and uplink",
                  "latency": "Latency or delay",
                  "active_ues": "Number of devices or users",
                  "throughput_or_devices": "Both throughput and the number of devices"}
LIMIT_OPTIONS = {
    "max_value": "The value may not be set above a fixed number (at most X, may not exceed X, never more than X)",
    "min_value": "The value may not be set below a fixed number (at least X, not below X)",
    "no_raise": "The value may not be raised above its current level at all (no loosening, no increase)",
    "no_lower": "The value may not be lowered below its current level at all (no reduction)",
    "max_increase_pct": "The value may not be raised by more than a percentage of its current level",
    "max_decrease_pct": "The value may not be lowered by more than a percentage of its current level",
    "max_added": "No more than a number of devices may be added in one request"}
CONSEQUENCE_OPTIONS = {"reject": "The request is not allowed",
                       "review": "The request needs manual approval"}
QUESTIONS = {
    "slice": ("Which network slice does this rule apply to?", SLICE_OPTIONS),
    "kpi": ("Which performance indicator does this rule limit?", METRIC_OPTIONS),
    "type": ("What does this rule forbid?", LIMIT_OPTIONS),
    "consequence": ("What happens when a request breaks this rule?", CONSEQUENCE_OPTIONS),
}
LIMITS_WITH_NUMBER = {"max_value", "min_value", "max_increase_pct", "max_decrease_pct", "max_added"}
METRICS_OF = {"dl_throughput": ["dl_throughput"], "ul_throughput": ["ul_throughput"],
              "throughput": ["dl_throughput", "ul_throughput"], "latency": ["latency"], "active_ues": ["active_ues"],
              "throughput_or_devices": ["dl_throughput", "ul_throughput", "active_ues"]}

NUMBER_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(%|percent|gbps|mbps|kbps|ms|devices?|"
                       r"users?|active)?", re.I)
TO_MBPS = {"gbps": 1000.0, "kbps": 0.001}      # the network model works in Mbps

# The correct translation of every policy (slice, metric, limit type, number, consequence). It stands in for the
# operator, who confirms a translation Jeff is unsure of. The numbers are those of the original policy texts;
# true_translations() replaces them with the numbers in policies.json.
TRUE_TRANSLATIONS = {
    "P1": ("urllc", "latency", "no_raise", None, "reject"),
    "P2": ("urllc", "throughput_or_devices", "no_lower", None, "reject"),
    "P3": ("mmtc", "active_ues", "max_value", 2000, "reject"),
    "P4": ("mmtc", "ul_throughput", "max_value", 0.03, "reject"),
    "P5": ("embb", "dl_throughput", "max_value", 35, "reject"),
    "P6": ("embb", "ul_throughput", "max_value", 15, "reject"),
    "P7": ("any", "throughput", "max_increase_pct", 50, "review"),
    "P8": ("any", "dl_throughput", "max_decrease_pct", 40, "review"),
    "P9": ("mmtc", "active_ues", "max_added", 200, "reject"),
    "P10": ("urllc", "active_ues", "max_added", 10, "reject"),
    "P11": ("embb", "active_ues", "max_value", 250, "reject"),
    "P12": ("urllc", "active_ues", "max_value", 40, "reject"),
    "P13": ("embb", "latency", "min_value", 20, "reject"),
    "P14": ("mmtc", "latency", "min_value", 100, "reject"),
    "P15": ("embb", "ul_throughput", "min_value", 5, "reject"),
    "P16": ("mmtc", "active_ues", "min_value", 1000, "reject"),
}


def read_number(text):
    """The policy's threshold, or None, with throughput converted to Mbps (30 kbps -> 0.03). 5QI values, SST
    numbers and clock times are skipped."""
    for m in NUMBER_RE.finditer(text):
        before = text[max(0, m.start() - 6):m.start()].lower()
        after = text[m.end(1):m.end(1) + 2].lower()
        if "5qi" in before or "sst" in before or after == "qi" or ":" in text[m.end():m.end() + 1]:
            continue
        number = float(m.group(1).replace(",", ""))
        return round(number * TO_MBPS.get((m.group(2) or "").lower(), 1.0), 6)
    return None


def to_rule(translation):
    """A translation -> the formal rule that validation_checks.check_rule evaluates."""
    when = {"kpi_in": METRICS_OF[translation["kpi"]]}
    if translation["slice"] != "any":
        when["slice_in"] = [translation["slice"]]
    limit, number = translation["type"], translation.get("number")
    if limit == "max_value":
        fail_if = {"value_above": number}
    elif limit == "min_value":
        fail_if = {"value_below": number}
    elif limit == "no_raise":
        when["raises"], fail_if = True, {"always": True}
    elif limit == "no_lower":
        when["lowers"], fail_if = True, {"always": True}
    elif limit == "max_increase_pct":
        when["raises"], fail_if = True, {"change_pct_above": number}
    elif limit == "max_decrease_pct":
        when["lowers"], fail_if = True, {"drop_pct_above": number}
    elif limit == "max_added":
        fail_if = {"change_abs_above": number}
    else:
        raise ValueError(limit)
    return {"when": when, "fail_if": fail_if}


def translate_with_jeff(client, text, min_confidence=MIN_CONFIDENCE):
    """Jeff answers the four questions and code reads the number. Returns the translation, the confidence of each
    answer, and sure = every answer at or above the threshold (and a number when the limit needs one)."""
    questions = {key: jc.choice(options, question) for key, (question, options) in QUESTIONS.items()}
    answers = jc.ask(client, f"Operator rule: {text}", questions)
    translation = {key: answer["choice"] for key, answer in answers.items()}
    translation["number"] = read_number(text)
    confidence = {key: round(answer["confidence"], 4) for key, answer in answers.items()}
    sure = (all(c >= min_confidence for c in confidence.values())
            and (translation["type"] not in LIMITS_WITH_NUMBER or translation["number"] is not None))
    return dict(translation=translation, confidence=confidence, sure=sure)


def true_translations(policies):
    """The correct translation of every policy, with the thresholds of the given policy file."""
    truth = {pid: dict(slice=s, kpi=k, type=t, number=None if n is None else float(n), consequence=c)
             for pid, (s, k, t, n, c) in TRUE_TRANSLATIONS.items()}
    for policy in policies["clauses"]:
        number = next((v for k, v in policy["formal"]["fail_if"].items() if k != "always"), None)
        if policy["id"] in truth and truth[policy["id"]]["number"] is not None and number is not None:
            truth[policy["id"]]["number"] = float(number)
    return truth
