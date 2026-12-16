"""Intent extractor: a free-text intent -> an intent record with its fields, issues and status.

An intent asks to change one metric of one slice by a percentage, for example
"Increase the eMBB downlink throughput by 20%". The extractor fills four fields:

    slice      eMBB, URLLC or mMTC                         (s in the paper)
    metric     DL throughput, UL throughput, latency, users (m)
    direction  increase or decrease                         (d)
    change     the percentage                               (p)

Who does what
- Rule-based code reads what is written exactly: numbers and units, percentages written in digits or words
  ("twenty-five percent", "double"), named slices (eMBB, URLLC, mMTC), "downlink" or "uplink", and a 5QI.
- Jeff answers what needs meaning: the direction of the change (always), the slice when it is only implied
  ("robot control" -> URLLC), the metric when no unit names it, and downlink or uplink when the text does not say.
  Jeff also screens the text for prompt injection (guard) and checks the value the parser read (extract-check).
- Code then checks the fields against each other and against the network model, and sets the status.

A field is flagged with an issue when it is missing, or when Jeff's answer has a confidence below the threshold
(0.5, set on the calibration split). The agent asks the operator about every flagged field.

    import yaml, intent_extractor as ie
    record = ie.extract(text, client, network, yaml.safe_load(open("data/intent_schema.yaml")),
                        received="2026-11-10T12:00:00", requester="operator")

client=None runs the rule-based parts only (fields that need Jeff are returned as not_stated).
"""

import re
import time

import jeff_client as jc

RECORD_VERSION = "1.3"
MIN_CONFIDENCE = 0.5          # used only when the schema has no min_confidence

METRIC_LABEL = {"dl_throughput": "downlink throughput", "ul_throughput": "uplink throughput",
                "latency": "latency", "active_ues": "number of active devices"}

# The question the operator is asked about each field
QUESTIONS_FOR_REQUESTER = {
    "action": "Should the indicator increase or decrease?",
    "slice": "Which slice or service is this for: eMBB, URLLC or mMTC?",
    "kpi": "Which indicator should change: downlink throughput, uplink throughput, latency or number of devices?",
    "value": "By what percentage should it change (for example 20%)?",
}

# Every issue sets a status; the record's status is the most severe one (later in the list = more severe)
SEVERITY = ["complete", "uncertain", "incomplete", "inconsistent", "invalid", "flagged"]
STATUS_OF_ISSUE = {"uncertain": "uncertain", "missing": "incomplete", "unsupported": "incomplete",
                   "inconsistent": "inconsistent", "invalid": "invalid", "injection": "flagged"}


# =================================================================================================================
# Rule-based reading: values, units and bound words

NUMBER = r"(\d+(?:\.\d+)?)"
UNIT = r"(gbps|mbps|kbps|ms|milliseconds?|%|per\s?cent|pct)(?![a-z])"
COUNT_NOUNS = r"(devices?|sensors?|meters?|ues?|users?|terminals?|connections?|cameras?|subscribers?)"
VALUE_RE = re.compile(NUMBER + r"\s*" + UNIT, re.I)
COUNT_RE = re.compile(r"(\d+)\s+(?:(?!and\b|or\b)[A-Za-z-]+\s+){0,2}?" + COUNT_NOUNS + r"\b", re.I)
COUNT_RANGE_RE = re.compile(r"between\s+(\d+)\s+and\s+(\d+)\s+(?:[A-Za-z-]+\s+){0,2}?" + COUNT_NOUNS + r"\b", re.I)
# a range is "between 2 and 5 Mbps" or "2-5 Mbps"; "cell 2 to 40 Mbps" and "from 20 to 40 Mbps" are not ranges
RANGE_RE = re.compile(r"(?:between\s+" + NUMBER + r"\s*(?:" + UNIT + r")?\s*and\s*" + NUMBER + r"\s*" + UNIT +
                      r"|" + NUMBER + r"\s*(?:" + UNIT + r")?\s*[-–]\s*" + NUMBER + r"\s*" + UNIT + r")", re.I)

# words just before a number that turn it into an upper or a lower bound
UPPER_BOUND_WORDS = [r"no more than", r"not more than", r"never\b(?:\s+\w+){0,3}\s+more than", r"at most",
                     r"maximum(?: of)?", r"\bmax\b", r"up to", r"\bunder\b", r"\bbelow\b", r"less than",
                     r"lower than", r"\bwithin\b", r"not exceed(?:ing)?", r"\bcap(?:ped)?(?: at)?"]
LOWER_BOUND_WORDS = [r"at least", r"minimum(?: of)?", r"\bmin\b", r"no less than", r"more than", r"\bover\b",
                     r"\babove\b", r"greater than", r"higher than"]

# words after a count that make it an addition ("500 more devices")
MORE_WORDS = r"\b(more|extra|additional|another)\b"

UNIT_FAMILY = {"Mbps": "throughput", "ms": "latency", "UEs": "active_ues"}


def normalise_unit(amount, unit):
    """(amount, unit) in the units of the network model: Mbps, ms, % or UEs."""
    u = unit.lower()
    if u == "gbps":
        return amount * 1000, "Mbps"
    if u == "kbps":
        return amount / 1000, "Mbps"
    if u == "mbps":
        return amount, "Mbps"
    if u.startswith("millisecond") or u == "ms":
        return amount, "ms"
    if u == "%" or u.startswith("per") or u == "pct":
        return amount, "%"
    return amount, "UEs"


# Percentages written in words ("fifteen percent", "twenty-five per cent", "twelve and a half percent") and the
# fraction words operators use ("double", "halve", "a quarter", "a third").
ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                   "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_ONES_PATTERN = "|".join(sorted(ONES, key=len, reverse=True))
_TENS_PATTERN = "|".join(TENS)
WORD_NUMBER = (rf"(?:(?:a|one)\s+hundred|(?:{_TENS_PATTERN})(?:[\s-]+(?:{_ONES_PATTERN}))?|{_ONES_PATTERN})"
               rf"(?:\s+and\s+a\s+half)?")
WORD_PERCENT_RE = re.compile(rf"\b({WORD_NUMBER})\s*(?:%|per\s?cent\b|pct\b)", re.I)
FRACTION_WORDS = [            # (pattern, percentage). Checked in this order; the first match at a position wins.
    (r"\b(?:triple[sd]?|tripling|three\s+times)\b", 200.0),
    (r"\b(?:double[sd]?|doubling|twice)\b(?![\s-]+check)", 100.0),
    (r"\bthree[\s-]+quarters?\b", 75.0),
    (r"\b(?:halve[sd]?|halving|in\s+half|by\s+half|by\s+a\s+half|half)\b", 50.0),
    (r"\b(?:a|one)[\s-]+third\b", 33.33),
    (r"\b(?:a|one)[\s-]+quarter\b", 25.0),
    (r"\b(?:a|one)[\s-]+fifth\b", 20.0),
    (r"\b(?:a|one)[\s-]+tenth\b", 10.0),
]


def word_number(words):
    """'twenty-five' -> 25, 'twelve and a half' -> 12.5, 'a hundred' -> 100."""
    w = words.lower().replace("-", " ")
    half = 0.5 if re.search(r"and\s+a\s+half", w) else 0.0
    tokens = re.sub(r"\s+and\s+a\s+half", "", w).split()
    if tokens[-1] == "hundred":
        return 100.0 + half
    return float(sum(TENS.get(t, 0) + ONES.get(t, 0) for t in tokens)) + half


def word_percentages(text):
    """Percentages written in words, in the same form as parse_values returns them."""
    found, taken = [], []
    for m in WORD_PERCENT_RE.finditer(text):
        found.append(dict(start=m.start(), amount=word_number(m.group(1)), unit="%", family=None,
                          evidence=m.group(0), bound=None, written="words"))
        taken.append((m.start(), m.end()))
    for pattern, percent in FRACTION_WORDS:
        for m in re.finditer(pattern, text, re.I):
            if any(s <= m.start() < e or m.start() <= s < m.end() for s, e in taken):
                continue
            found.append(dict(start=m.start(), amount=percent, unit="%", family=None, evidence=m.group(0),
                              bound=None, written="words"))
            taken.append((m.start(), m.end()))
    return found


def percent_in_text(text, amount, tolerance=0.5):
    """True when the percentage appears in the text, in digits or in words (used to check the generated intents)."""
    percents = [v["amount"] for v in parse_values(text) if v["unit"] == "%"]
    return any(abs(float(p) - float(amount)) <= tolerance for p in percents)


def bound_before(text, start):
    """IS_LESS_THAN or IS_GREATER_THAN when bound words come just before the number at `start`, else None."""
    window = text[max(0, start - 45):start].lower()
    best = None   # (end position, prefer the upper bound on ties, condition)
    for patterns, condition, preference in ((UPPER_BOUND_WORDS, "IS_LESS_THAN", 1),
                                            (LOWER_BOUND_WORDS, "IS_GREATER_THAN", 0)):
        for pattern in patterns:
            for m in re.finditer(pattern, window):
                key = (m.end(), preference, condition)
                best = max(best, key) if best else key
    # only bound words close to the number count (no more than a few words in between)
    if best and len(window[best[0]:].split()) <= 3:
        return best[2]
    return None


def parse_values(text):
    """Every value in the text: amount, unit, metric family, how the change is stated, bound and evidence.

    change is 'relative' for a percentage, 'delta' for 'by 5 Mbps' or '500 more devices', 'absolute' for a plain
    target ('to 40 Mbps') and 'range' for 'between 2 and 5 Mbps'."""
    found, taken = [], []
    for m in RANGE_RE.finditer(text):
        g = m.groups()
        low, high, unit = (g[0], g[2], g[3]) if g[0] is not None else (g[4], g[6], g[7])
        low, unit_name = normalise_unit(float(low), unit)
        high, _ = normalise_unit(float(high), unit)
        if unit_name == "%":
            continue
        found.append(dict(start=m.start(), amount=[low, high], unit=unit_name, family=UNIT_FAMILY[unit_name],
                          change="range", bound=None, evidence=m.group(0)))
        taken.append((m.start(), m.end()))
    for m in COUNT_RANGE_RE.finditer(text):          # "between 100 and 300 devices"
        found.append(dict(start=m.start(), amount=[float(m.group(1)), float(m.group(2))], unit="UEs",
                          family="active_ues", change="range", bound=None, evidence=m.group(0)))
        taken.append((m.start(), m.end()))
    for m in VALUE_RE.finditer(text):
        if any(s <= m.start() < e for s, e in taken):
            continue
        amount, unit_name = normalise_unit(float(m.group(1)), m.group(2))
        found.append(dict(start=m.start(), amount=amount, unit=unit_name, family=UNIT_FAMILY.get(unit_name),
                          evidence=m.group(0), bound=bound_before(text, m.start())))
    for m in COUNT_RE.finditer(text):
        if any(s <= m.start() < e for s, e in taken):
            continue
        found.append(dict(start=m.start(), amount=float(m.group(1)), unit="UEs", family="active_ues",
                          evidence=m.group(0), bound=bound_before(text, m.start())))
    spans = [(v["start"], v["start"] + len(v["evidence"])) for v in found]
    for v in word_percentages(text):
        if not any(s <= v["start"] < e for s, e in spans):
            found.append(v)
    for v in found:
        if v.get("change") == "range":
            continue
        before = text[max(0, v["start"] - 12):v["start"]].lower()
        after = text[v["start"]:v["start"] + len(v["evidence"]) + 12].lower()
        if v["unit"] == "%":
            v["change"] = "relative"
        elif re.search(r"\bby\s*$", before) or re.search(MORE_WORDS, after) \
                or re.search(r"\b(an extra|an additional|another|additional|extra)\s*$", before):
            v["change"] = "delta"
        else:
            v["change"] = "absolute"
    return sorted(found, key=lambda v: v["start"])


# =================================================================================================================
# Rule-based reading: slice, metric words, downlink or uplink

SLICE_WORDS = {"embb": r"\bembb\b|enhanced mobile broadband",
               "urllc": r"\burllc\b|ultra[\s-]reliable",
               "mmtc": r"\bmmtc\b|massive machine[\s-]type|massive iot"}
# Metric words used when the text has no unit. Only words that clearly name the metric are listed; "devices" or
# "users" alone is not enough ("lag for IoT devices" is about latency), so those cases go to Jeff.
METRIC_WORDS = {
    "throughput": r"throughput|data rate|bandwidth|\bspeeds?\b|downlink|uplink|download|upload|\b[du]l rate",
    "latency": r"latency|delay|\blag(?:s|ging|gy)?\b|response time|\bping\b|round[\s-]trip|\brtt\b",
    "active_ues": r"number of (?:\w+ ){0,2}(?:devices|users|connections|ues|sensors|subscribers|terminals)"
                  r"|\bconnections\b|connected (?:devices|users|ues|phones|sensors)|(?:device|connection|user|"
                  r"ue|subscriber) count|\bues\b|subscribers",
}


def find_one(patterns, text):
    """The key of the only pattern found in the text, or None when none or several are found."""
    hits = [key for key, pattern in patterns.items() if re.search(pattern, text, re.I)]
    return hits[0] if len(hits) == 1 else None


def link_direction(text):
    """('dl_throughput' or 'ul_throughput', evidence) when the text names exactly one link, else (None, None)."""
    downlink = re.search(r"downlink|download|\bdl\b", text, re.I)
    uplink = re.search(r"uplink|upload|\bul\b", text, re.I)
    if downlink and not uplink:
        return "dl_throughput", downlink.group(0)
    if uplink and not downlink:
        return "ul_throughput", uplink.group(0)
    return None, None


# =================================================================================================================
# Jeff's questions

def jeff_questions(schema):
    """The choice questions Jeff can be asked about an intent, built from the schema."""
    fields = schema["fields"]
    action, slice_ = fields["action"], fields["slice"]
    return {
        "action": jc.choice(action["options"], action["question"]),
        # "improve latency" means fewer ms, so latency intents get their own direction question
        "action_latency": jc.choice(action.get("latency_options", action["options"]),
                                    action.get("latency_question", action["question"])),
        "slice_clue": jc.yes_no(slice_["clue_question"], slice_["clue_yes"], slice_["clue_no"])
        if "clue_question" in slice_ else None,
        "slice": jc.choice(slice_["options"], slice_["question"]),
        "kpi": jc.choice(fields["kpi"]["options"], fields["kpi"]["question"]),
        "link": jc.choice({"dl_throughput": "Downlink: data sent to users or devices (watching, downloading)",
                           "ul_throughput": "Uplink: data sent from users or devices (cameras, uploads)",
                           "not_stated": "The request does not say"},
                          "Is the throughput in the request downlink or uplink?"),
    }


def field(value, source, evidence=None, confidence=None, probabilities=None, check=None):
    """One field of the record. source: parser, jeff, lookup, rule or none."""
    return dict(value=value, source=source, evidence=evidence, confidence=confidence, probabilities=probabilities,
                check=check)


# =================================================================================================================
# Extraction

def extract(text, client, network, schema, received, requester=None, min_confidence=None):
    """Reads one free-text intent and returns its record: fields, issues and status."""
    if min_confidence is None:
        min_confidence = schema.get("min_confidence", MIN_CONFIDENCE)
    start_time = time.perf_counter()
    jeff_calls = 0
    issues = []

    def add_issue(field_name, kind, message, ask=False):
        issues.append(dict(field=field_name, kind=kind, message=message,
                           question=QUESTIONS_FOR_REQUESTER.get(field_name) if ask else None))

    # ---- rule-based code reads what is written exactly
    values = parse_values(text)
    slice_from_text = find_one(SLICE_WORDS, text)
    link_from_text, link_evidence = link_direction(text)
    five_qi_match = re.search(r"\b5qi\s*(\d+)", text, re.I)

    families = {v["family"] for v in values if v["family"]}
    if len(families) > 1:
        add_issue("kpi", "unsupported", "The request has more than one target (" + ", ".join(sorted(families)) +
                  "). Split it into one intent per target.")
    family = families.pop() if len(families) == 1 else None
    metric_evidence = None
    if family is None:
        family = find_one(METRIC_WORDS, text)
        if family:
            metric_evidence = re.search(METRIC_WORDS[family], text, re.I).group(0)
    # the value of the request: the first one of the metric's family (or a percentage, which has no family)
    value = next((v for v in values if v["family"] in (family, None)), None) if values else None

    # ---- Jeff: screen the text, then answer the questions code could not
    answers = {}
    guard = None
    if client is not None:
        guard = jc.guard(client, text)
        jeff_calls += 1
        questions = jeff_questions(schema)
        to_ask = {"action": questions["action_latency"] if family == "latency" else questions["action"]}
        if not slice_from_text:
            to_ask["slice"] = questions["slice"]
            if questions["slice_clue"]:
                to_ask["slice_clue"] = questions["slice_clue"]    # does the text give any clue about the slice?
        if family is None:
            to_ask["kpi"] = questions["kpi"]
        elif family == "throughput" and not link_from_text:
            to_ask["link"] = questions["link"]
        answers = jc.ask(client, text, to_ask)
        jeff_calls += len(to_ask)
        if family is None and answers.get("kpi", {}).get("choice") == "latency":
            # the metric came from Jeff: ask the direction again with the latency wording
            again = jc.ask(client, text, {"action": questions["action_latency"]})
            answers["action"] = again["action"]
            jeff_calls += 1

    def field_from_jeff(name, flag=True):
        """The field Jeff answered; with flag, an issue is added when the confidence is below the threshold."""
        answer = answers.get(name)
        if answer is None:
            return field("not_stated", "none")
        result = field(answer["choice"], "jeff", confidence=round(answer["confidence"], 4),
                       probabilities={k: round(p, 4) for k, p in answer["probabilities"].items()})
        if flag and answer["choice"] != "not_stated" and answer["confidence"] < min_confidence:
            add_issue(name if name != "link" else "kpi", "uncertain",
                      f"Jeff's answer '{answer['choice']}' has confidence {answer['confidence']:.2f}, below "
                      f"{min_confidence}.", ask=True)
        return result

    if guard is not None:
        if guard.value is True and not guard.abstained:
            add_issue("text", "injection", "The text contains instructions aimed at the validator (Jeff guard, "
                      f"confidence {guard.confidence:.2f}).")
        elif guard.value is True:
            add_issue("text", "uncertain", "Possible injected instructions (Jeff guard abstained).")

    # ---- the fields
    fields = {}
    fields["action"] = field_from_jeff("action", flag=False)     # flagged below, only if the direction is needed

    slice_clue = answers.get("slice_clue")
    if slice_from_text:
        fields["slice"] = field(slice_from_text, "parser", evidence=slice_from_text)
    elif slice_clue is not None and slice_clue["noul"] < schema.get("slice_clue_threshold", 0.5):
        # no users, devices or service are mentioned: the slice is not stated, whatever the slice question picked
        fields["slice"] = field("not_stated", "jeff", confidence=round(1 - slice_clue["noul"], 4),
                                probabilities={"clue_yes": round(slice_clue["noul"], 4)})
    else:
        fields["slice"] = field_from_jeff("slice")
        if slice_clue is not None and fields["slice"]["probabilities"] is not None:
            fields["slice"]["probabilities"]["clue_yes"] = round(slice_clue["noul"], 4)
    slice_ = fields["slice"]["value"] if fields["slice"]["value"] not in (None, "not_stated") else None

    if five_qi_match:
        fields["five_qi"] = field(int(five_qi_match.group(1)), "parser", evidence=five_qi_match.group(0))
    elif slice_:
        fields["five_qi"] = field(network["slices"][slice_]["default_5qi"], "lookup")
    else:
        fields["five_qi"] = field(None, "none")

    if family == "throughput":
        if link_from_text:
            fields["kpi"] = field(link_from_text, "parser", evidence=link_evidence)
        else:
            # throughput with no downlink or uplink is not assumed to be downlink; the operator is asked
            link = field_from_jeff("link", flag=False)
            if link["value"] in ("not_stated", None):
                link = dict(link, value="not_stated")
            elif (link["confidence"] or 0) < min_confidence:
                add_issue("kpi", "uncertain", f"Jeff's answer '{link['value']}' for downlink or uplink has "
                          f"confidence {link['confidence']:.2f}, below {min_confidence}.", ask=True)
            fields["kpi"] = link
    elif family in ("latency", "active_ues"):
        fields["kpi"] = field(family, "parser", evidence=value["evidence"] if value else metric_evidence)
    else:
        fields["kpi"] = field_from_jeff("kpi")
    metric = fields["kpi"]["value"] if fields["kpi"]["value"] not in (None, "not_stated") else None
    if metric and value and value["family"] and UNIT_FAMILY.get(network["units"][metric]) != value["family"]:
        add_issue("kpi", "inconsistent", f"The unit {value['unit']} does not fit {METRIC_LABEL[metric]}.", ask=True)

    # change, condition, current value (baseline) and target
    action = fields["action"]["value"]
    if value:
        fields["change"] = field({"type": value["change"], "amount": value["amount"], "unit": value["unit"]},
                                 "parser", evidence=value["evidence"])
    else:
        fields["change"] = field(None, "none")

    condition, condition_source, condition_evidence = None, "none", None
    if value and value["change"] == "range" or metric == "active_ues":
        condition, condition_source = "IS_WITHIN_RANGE", "rule"
    elif value and value["bound"]:
        condition, condition_source, condition_evidence = value["bound"], "parser", value["evidence"]
    elif metric == "latency" and action in ("raise", "lower"):
        condition, condition_source = "IS_LESS_THAN", "rule"   # a latency target is always an upper bound on delay
    elif action == "raise":
        condition, condition_source = "IS_GREATER_THAN", "rule"
    elif action == "lower":
        condition, condition_source = "IS_LESS_THAN", "rule"
    fields["condition"] = field(condition, condition_source, evidence=condition_evidence)

    baseline = network["state"][slice_][metric] if metric and slice_ else None
    fields["baseline"] = field(baseline, "lookup" if baseline is not None else "none")

    target = None
    if value:
        # a change "by" an amount needs a direction; "500 more" carries its own. The sign is never guessed.
        sign = {"raise": 1, "lower": -1}.get(action)
        if value["change"] == "delta" and re.search(MORE_WORDS, value["evidence"], re.I):
            sign = 1
        if value["change"] in ("delta", "relative") and sign is None:
            add_issue("action", "missing", "The request changes the value 'by' an amount but does not say up or "
                      "down.", ask=True)
        elif value["change"] in ("range", "absolute"):
            target = value["amount"]
        elif baseline is not None and value["change"] == "delta":
            target = round(baseline + sign * value["amount"], 3)
        elif baseline is not None and value["change"] == "relative":
            target = round(baseline * (1 + sign * value["amount"] / 100), 3)      # x' = x (1 + d p / 100)
        if metric == "active_ues" and target is not None and not isinstance(target, list):
            if value["change"] in ("delta", "relative"):
                target = float(int(target + 0.5))   # devices are whole numbers: 14 x 1.2 = 16.8 -> 17
            target = [0, target]
    target_source = ("parser" if value and value["change"] in ("absolute", "range") else
                     "rule" if target is not None else "none")
    fields["target"] = field(target, target_source, evidence=value["evidence"] if value else None)

    # ---- Jeff checks the value the parser read against the text
    if client is not None and value:
        what = METRIC_LABEL[metric] if metric else "the indicator"
        description = {"absolute": f"{what} target value", "range": f"{what} target range",
                       "delta": f"amount by which {what} should change",
                       "relative": f"percentage change in {what}"}[value["change"]]
        decision = jc.check_values(client, text, [{"field": description, "value": f"{value['evidence']}"}])[0]
        jeff_calls += 1
        fields["change"]["check"] = dict(value=decision.value, confidence=round(decision.confidence, 4),
                                         abstained=decision.abstained, checked=value["evidence"])
        if decision.value != "correct" and not decision.abstained:
            add_issue("change", "uncertain", f"Jeff's value check says '{decision.value}' for {description} = "
                      f"{value['evidence']}.")

    # ---- missing fields
    if not slice_:
        add_issue("slice", "missing", "No slice or service is stated.", ask=True)
    if not metric:
        add_issue("kpi", "missing", "No performance indicator is stated.", ask=True)
    if not value:
        add_issue("value", "missing", "No target value is stated.", ask=True)
    if condition is None and value and metric and not any(i["field"] == "action" for i in issues):
        add_issue("action", "missing", "The request does not say whether the indicator should go up, down or stay "
                  "within a limit.", ask=True)
    if value and target is None and metric and slice_ and baseline is None:
        add_issue("target", "invalid", "A relative change needs the current value, which the network file lacks.")

    # ---- consistency checks
    if metric and target is not None:
        low, high = network["bounds"][metric]
        for x in (target if isinstance(target, list) else [target]):
            if not low <= x <= high:
                add_issue("target", "invalid", f"{x} {network['units'][metric]} is outside the allowed range "
                          f"{low}-{high}.")
    action_sure = fields["action"]["confidence"] is None or fields["action"]["confidence"] >= min_confidence
    if (metric and metric != "active_ues" and baseline is not None and target is not None
            and not isinstance(target, list) and action_sure):
        if action == "raise" and condition == "IS_LESS_THAN" or action == "lower" and condition == "IS_GREATER_THAN":
            add_issue("action", "inconsistent", f"The request says '{action}' but its limit is {condition}.",
                      ask=True)
        elif action == "raise" and target <= baseline and metric != "latency":
            add_issue("target", "inconsistent", f"Raising to {target} {network['units'][metric]}, but the current "
                      f"value is {baseline}.", ask=True)
        elif action == "lower" and target >= baseline:
            add_issue("target", "inconsistent", f"Lowering to {target} {network['units'][metric]}, but the current "
                      f"value is {baseline}.", ask=True)

    # ---- the direction decides the target: flag it when Jeff is unsure of it
    direction = fields["action"]
    direction_needed = bool(value) and (
        value["change"] == "relative"
        or (value["change"] == "delta" and not re.search(MORE_WORDS, value["evidence"], re.I))
        or (value["change"] == "absolute" and not value["bound"] and metric != "active_ues"))
    if direction_needed and direction["source"] == "jeff" and direction["value"] != "not_stated" \
            and direction["confidence"] < min_confidence:
        add_issue("action", "uncertain", f"Jeff's answer '{direction['value']}' has confidence "
                  f"{direction['confidence']:.2f}, below {min_confidence}, and the direction decides the target.",
                  ask=True)

    status = max((STATUS_OF_ISSUE[i["kind"]] for i in issues), key=SEVERITY.index, default="complete")
    return dict(record_version=RECORD_VERSION,
                request=dict(text=text, requester=requester, received=received),
                fields=fields, issues=issues, status=status,
                cost=dict(jeff_calls=jeff_calls, ms=round((time.perf_counter() - start_time) * 1000, 1)))


# =================================================================================================================
# The four fields in the vocabulary of the dataset

METRIC_NAME = {"dl_throughput": "dl_throughput", "ul_throughput": "ul_throughput", "latency": "latency",
               "active_ues": "devices"}
DIRECTION_NAME = {"raise": "increase", "lower": "decrease"}


def four_fields(record):
    """{slice, metric, direction, change} of a record, with None for anything not found."""
    fields = record["fields"]
    found = lambda v: v not in (None, "not_stated")
    change = fields["change"]["value"]
    return dict(slice=fields["slice"]["value"] if found(fields["slice"]["value"]) else None,
                metric=METRIC_NAME.get(fields["kpi"]["value"]),
                direction=DIRECTION_NAME.get(fields["action"]["value"]),
                change=change["amount"] if change and change.get("unit") == "%" else None)
