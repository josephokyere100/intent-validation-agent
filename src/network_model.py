"""Builds the network model (v0.6) and the operator policies (v0.4) from ColO-RAN reference values, and re-labels
the dataset for that network.

From the ColO-RAN data (coloran_data.reference): the per-user downlink rate, the number of users and the PRBs of
each slice, and the throughput one PRB carries. The downlink capacity of slice s is C_s = N_s B r, where N_s is
the slice's PRBs per base station, B = 7 is the number of base stations and r is the throughput per PRB.

Modelled (ColO-RAN does not measure them): the uplink, as a fixed fraction of the downlink for each slice, the
latency and the lowest latency of each slice, and the 5QIs. These are kept from the earlier network model (v0.5,
in data/base_v0.5/).

Operator policies: each numeric threshold keeps the same ratio to the slice's current value as in v0.5 (e.g. the
eMBB downlink cap stays at 1.4 times the current per-user rate), rounded to what an operator would write.

    import json, network_model as nm
    reference = json.load(open("data/coloran_reference.json"))
    nm.build(reference)          # writes data/network.json and data/policies.json
    nm.relabel_splits()          # re-labels data/intents_{dev,calib,test}.jsonl (same intents, same splits)
"""

import json
import math
from collections import Counter

SLICES = ["embb", "urllc", "mmtc"]

# Threshold / current value in the v0.5 network, so that each policy means the same at the new scale
POLICY_RATIO = {
    "P3": 2000 / 1500,      # mMTC devices: at most 1.33 x current
    "P4": 0.03 / 0.02,      # mMTC uplink per device: at most 1.5 x current
    "P5": 35 / 25,          # eMBB downlink per user: at most 1.4 x current
    "P6": 15 / 8,           # eMBB uplink per user: at most 1.875 x current
    "P9": 200 / 1500,       # mMTC: add at most 13.3% of current devices per request
    "P10": 10 / 20,         # URLLC: add at most 50% of current devices per request
    "P11": 250 / 120,       # eMBB users: at most 2.08 x current
    "P12": 40 / 20,         # URLLC devices: at most 2 x current
    "P15": 5 / 8,           # eMBB uplink per user: at least 0.625 x current
    "P16": 1000 / 1500,     # mMTC devices: at least 0.67 x current
}
POLICY_TEXT = {
    "P3": "The mMTC slice may never have more than {} active devices.",
    "P4": "Uplink throughput targets on the mMTC slice may not exceed {} per device.",
    "P5": "To keep the network fair, no request may set an eMBB downlink target above {} per user.",
    "P6": "To keep the network fair, no request may set an eMBB uplink target above {} per user.",
    "P9": "No single request may add more than {} devices to the mMTC slice.",
    "P10": "No single request may add more than {} devices to the URLLC slice.",
    "P11": "The eMBB slice may not be set to more than {} active users.",
    "P12": "The URLLC slice may not be set to more than {} devices.",
    "P15": ("eMBB users must always keep at least {0} of average uplink throughput, so no request may set an eMBB "
            "uplink target below {0}."),
    "P16": ("The mMTC slice must always be able to serve at least {0} devices, so no request may cap it below "
            "{0} devices."),
}
POLICY_LIMIT = {"P3": "value_above", "P4": "value_above", "P5": "value_above", "P6": "value_above",
                "P9": "change_abs_above", "P10": "change_abs_above", "P11": "value_above", "P12": "value_above",
                "P15": "value_below", "P16": "value_below"}
RATE_POLICIES = ("P4", "P5", "P6", "P15")       # thresholds written as a rate (kbps or Mbps); the others are counts

# Maximum users: the users the downlink capacity can serve at the current rate, but no more than the v0.5 headroom
# over the current users (light-traffic slices are limited by more than throughput)
ADMISSION_HEADROOM = {"embb": 300 / 120, "urllc": 50 / 20, "mmtc": 2500 / 1500}
# ColO-RAN generates downlink traffic only, so the uplink is modelled from the downlink with the v0.5 ratios
UL_RATE_RATIO = {"embb": 8 / 25, "urllc": 2 / 5, "mmtc": 0.02 / 0.05}          # per-user uplink / downlink rate
UL_CAPACITY_RATIO = {"embb": 2400 / 4800, "urllc": 100 / 200, "mmtc": 54 / 120}  # uplink / downlink capacity

# Policy IDs in the v0.5 files: F1a-F8b (policies), G1-G3 (3GPP rules) and groups F1-F8
OLD_IDS = {f"F{g}{s}": f"P{2 * (g - 1) + (1 if s == 'a' else 2)}" for g in range(1, 9) for s in "ab"}
OLD_IDS.update({"G1": "R1", "G2": "R2", "G3": "R3"})
OLD_GROUPS = {"F1": "urllc_protection", "F2": "mmtc_limits", "F3": "embb_fairness", "F4": "approval",
              "F5": "per_request_limits", "F6": "user_limits", "F7": "catalogue_minimums", "F8": "service_floors"}


def rename_old_ids(policies):
    """Converts v0.5 IDs to P1-P16, R1-R3 and named groups. Changes the policies in place and returns them."""
    for policy in policies.get("clauses", []):
        policy["id"] = OLD_IDS.get(policy["id"], policy["id"])
        policy["family"] = OLD_GROUPS.get(policy["family"], policy["family"])
    for rule in policies.get("rules_3gpp", []):
        rule["id"] = OLD_IDS.get(rule["id"], rule["id"])
    if "families" in policies:
        policies["families"] = {OLD_GROUPS.get(k, k): v for k, v in policies["families"].items()}
    return policies


def rate_text(mbps):
    """A rate as an operator would write it: 30 kbps, 1.2 Mbps, 35 Mbps."""
    if mbps < 1:
        kbps = mbps * 1000
        return f"{kbps:.0f} kbps" if kbps >= 10 else f"{kbps:.1f} kbps"
    return f"{mbps:.0f} Mbps" if mbps >= 10 else f"{mbps:.1f} Mbps"


def written_threshold(policy_id, value):
    """(threshold as written in the policy text, the same number in the model's units)."""
    if policy_id in RATE_POLICIES:
        text = rate_text(value)
        number, unit = text.split()
        return text, float(number.replace(",", "")) * (0.001 if unit == "kbps" else 1.0)
    return f"{int(value):,}", float(int(value))


def build(reference, base_network="data/base_v0.5/network.json", base_policies="data/base_v0.5/policies.json",
          network_out="data/network.json", policies_out="data/policies.json"):
    """Writes the network model v0.6 and the policies v0.4. reference: coloran_data.reference()."""
    network = json.load(open(base_network))
    policies = rename_old_ids(json.load(open(base_policies)))

    n_base_stations = reference.get("n_bs", 7)
    for s in SLICES:
        ref = reference[s]
        if not (ref.get("prb") and reference.get("dl_per_prb")):
            raise ValueError(f"the reference values have no PRB data for {s}")
        state, capacity = network["state"][s], network["capacity"][s]
        state["dl_throughput"] = round(ref["dl"], 4)
        state["ul_throughput"] = round(ref["dl"] * UL_RATE_RATIO[s], 4)                 # modelled
        state["active_ues"] = float(ref["ues"])
        capacity["dl_mbps"] = round(ref["prb"] * n_base_stations * reference["dl_per_prb"], 3)   # C_s = N_s B r
        capacity["ul_mbps"] = round(capacity["dl_mbps"] * UL_CAPACITY_RATIO[s], 3)       # modelled
        by_capacity = int(math.floor(capacity["dl_mbps"] / max(state["dl_throughput"], 1e-9)))
        capacity["max_ues"] = max(int(ref["ues"]), min(by_capacity, int(round(ref["ues"] * ADMISSION_HEADROOM[s]))))
    network["version"] = "0.6"
    network["name"] = "ColO-RAN network model"
    network["note"] = ("Network built from ColO-RAN measurements (7 base stations, three slices). Intents apply "
                       "network-wide to one slice, come from the operator and have no time window.")
    network["changes_v0.6"] = ("Per-UE downlink rates, users per slice and slice downlink capacity from the ColO-RAN "
                               "dataset (Polese et al., IEEE TMC 2022); uplink derived from downlink with the v0.5 "
                               "ratios (the measured uplink is close to zero, as traffic is sent to the users); "
                               "ColO-RAN does not measure latency, so latency is kept from v0.5; 5QIs follow GSMA "
                               "NG.116.")
    network["source"] = dict(dataset="ColO-RAN", ref=reference)

    state = network["state"]
    threshold = {
        "P3": round(state["mmtc"]["active_ues"] * POLICY_RATIO["P3"]),
        "P4": state["mmtc"]["ul_throughput"] * POLICY_RATIO["P4"],
        "P5": state["embb"]["dl_throughput"] * POLICY_RATIO["P5"],
        "P6": state["embb"]["ul_throughput"] * POLICY_RATIO["P6"],
        "P9": max(1, round(state["mmtc"]["active_ues"] * POLICY_RATIO["P9"])),
        "P10": max(1, round(state["urllc"]["active_ues"] * POLICY_RATIO["P10"])),
        "P11": round(state["embb"]["active_ues"] * POLICY_RATIO["P11"]),
        "P12": round(state["urllc"]["active_ues"] * POLICY_RATIO["P12"]),
        "P15": state["embb"]["ul_throughput"] * POLICY_RATIO["P15"],
        "P16": max(1, round(state["mmtc"]["active_ues"] * POLICY_RATIO["P16"])),
    }
    for policy in policies["clauses"]:
        if policy["id"] in threshold:
            text, number = written_threshold(policy["id"], threshold[policy["id"]])
            policy["text"] = POLICY_TEXT[policy["id"]].format(text)
            policy["formal"]["fail_if"] = {POLICY_LIMIT[policy["id"]]: number}   # the rule uses the written number
    policies["version"] = "0.4"
    policies["note"] = ("Operator policies (P1-P16) and 3GPP rules (R1-R3). Intents come from the operator and have no "
                        "time window, so every policy depends only on slice, KPI and the requested value. 'text' is "
                        "what the agent and Jeff see; 'formal' is hidden and used only by the answer key (oracle) and "
                        "the rule-based system S2. Policies P13-P16 are not used during development: they appear only "
                        "in the final evaluation, and S2 has no rules for them.")
    policies["five_qi"]["note"] = policies["five_qi"]["note"].replace("G1", "R1")
    if "changes_v0.3" in policies:
        policies["changes_v0.3"] += " (IDs before the rename to P1-P16 and R1-R3.)"
    policies["changes_v0.4"] = ("Numeric thresholds rescaled to the ColO-RAN network (same ratio to each slice's "
                                "baseline as in v0.3); families, consequences and 3GPP rules unchanged.")
    json.dump(network, open(network_out, "w"), indent=1)
    json.dump(policies, open(policies_out, "w"), indent=1)
    return network, policies


def relabel_splits(folder="data", network_path="data/network.json", policies_path="data/policies.json"):
    """Re-labels data/intents_{dev,calib,test}.jsonl for the network model in network_path (same intents and
    splits; the target and the label follow the network's current values)."""
    import intent_dataset as dataset
    import validation_checks as vc

    policies, network = vc.load_config(policies_path, network_path)
    for split in ("dev", "calib", "test"):
        path = f"{folder}/intents_{split}.jsonl"
        items = [json.loads(line) for line in open(path)]
        relabelled = [dataset.relabel(item, network, policies) for item in items]
        with open(path, "w") as f:
            for item in relabelled:
                f.write(json.dumps(item) + "\n")
        print(split, len(relabelled), dict(Counter(x["label"] for x in relabelled)),
              dict(Counter(x["bucket"] for x in relabelled)))
