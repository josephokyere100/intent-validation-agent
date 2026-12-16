"""The intent validation agent, built as a LangGraph state graph.

    interpret ──► injection? ──► stop (REJECT)
        │
        ├── a field is missing or uncertain ──► weigh ──► ask the operator ──► answer ──► select
        │                                                      └── no answer ──► clarify (CLARIFY)
        ▼
      select ◄─────────────┐      Jeff picks the next tool; the coverage guardrail runs any required
        ├──► capacity ─────┤      tool that is still missing before a decision is allowed
        ├──► policy ───────┤      operator policies, from the rule memory (each policy translated once)
        ├──► standards ────┘      3GPP rules (TS 23.501 5QI table)
        ▼
      decide ──► ACCEPT / REJECT / CLARIFY, with a confidence, the failed rules and a trace (the JSON report)

Who does what
- Jeff reads the meaning of the intent (intent_extractor), translates each policy once (policy_translator) and
  picks the next tool. It never compares numbers.
- Rule-based code reads the numbers and runs every check exactly (validation_checks).

The baselines and variants in the paper are options of build_graph, so they all read intents in the same way:
    capacity-only check          tools=["capacity"]
    fixed rules                  groups=development_groups(policies)   (policies P1-P12 only)
    agent without clarification  uncertainty=False
    fixed tool order             route="fixed"
    without coverage guardrail   guardrail=False
    operator errors              operator_wrong=0.1, operator_silent=0.1, operator=False
The LLM agent is in llm_agent.py.
"""

import json
import random
import time
import zlib
from typing import TypedDict

import intent_dataset as dataset
import intent_extractor as ie
import jeff_client as jc
import policy_translator as pt
import validation_checks as vc

# The validation tools, as Jeff sees them when it picks the next one
TOOLS = {
    "capacity": "Capacity check: can the slice deliver the requested target with its radio resources?",
    "policy": "Operator policy check: does the request break any operator policy (caps, limits, approvals)?",
    "standards": "3GPP check: does the request respect the QoS rules of the slice's 5QI (packet delay budget)?",
}
DECIDE = "none"          # the tool-route adapter's label for "no more tools": go to the decision

# Alternative wording of the tool-selection question, tuned on the development split. It did not help (Jeff's
# choice was kept in 482 of 691 steps, against 544 of 712 with the wording above), so it is used only as a variant.
TOOLS_V2 = {
    "capacity": "Capacity check: compare the requested target with the slice's capacity. Always needed.",
    "policy": "Operator policy check: compare the request with the operator's policies. Always needed.",
    "standards": "3GPP check: compare a latency target with the 5QI packet delay budget. Needed when the metric is "
                 "latency.",
}
DECIDE_V2 = ("Decide now. Only allowed when every needed check (capacity, policy, and 3GPP for latency) has been "
             "run.")
ASK_V2 = "Ask the operator. Not needed here: the request has already been read and confirmed."

# Field names: in the intent record (extractor) -> in the dataset and the questions to the operator
FIELD_NAMES = {"action": "direction", "kpi": "metric", "value": "change", "slice": "slice"}

# How the simulated operator gives a wrong answer, for the robustness test
WRONG_ANSWER = {
    "direction": lambda v, rng: {"increase": "decrease", "decrease": "increase"}[v],
    "slice": lambda v, rng: rng.choice([x for x in ("embb", "urllc", "mmtc") if x != v]),
    "metric": lambda v, rng: rng.choice([x for x in ("dl_throughput", "ul_throughput", "latency", "devices")
                                         if x != v]),
    "change": lambda v, rng: round(v * rng.choice([0.5, 2.0]), 1),
}

# Fields whose every possible answer can be tried by the "ask only if the decision changes" variant
POSSIBLE_ANSWERS = {"action": ("direction", ["increase", "decrease"]), "slice": ("slice", ["embb", "urllc", "mmtc"])}


# =================================================================================================================
# Rule memory: every operator policy translated once

def build_rule_memory(policies, client=None, truth=None):
    """Translates every policy once. Returns ({policy id: rule}, number of operator confirmations).

    With Jeff, each policy is translated by Jeff and code reads the number. A translation Jeff is unsure of is
    confirmed by the operator; here the operator's confirmation is simulated with the true translation (truth).
    Without Jeff (client=None), the true translations are used."""
    memory, confirmations = {}, 0
    for policy in policies["clauses"]:
        if client is not None:
            result = pt.translate_with_jeff(client, policy["text"])
            translation, by, sure = result["translation"], "jeff", result["sure"]
            if not sure and truth is not None:
                translation, by = dict(truth[policy["id"]]), "operator"
                confirmations += 1
        else:
            translation, by, sure = dict(truth[policy["id"]]), "truth", True
        memory[policy["id"]] = dict(text=policy["text"], translation=translation, formal=pt.to_rule(translation),
                                    consequence=translation["consequence"], by=by, sure=sure)
    return memory, confirmations


# =================================================================================================================
# Tools (rule-based)

def run_tool(name, intent, network, policies, memory, groups=None):
    """Runs one validation tool. Returns [{id, outcome, consequence, evidence}], one entry per rule that applies.
    groups: limit the operator policies to these groups (the fixed-rules baseline)."""
    if name == "capacity":
        result = vc.capacity_check(intent, network)
        return [dict(id="capacity", outcome=result["outcome"], consequence="reject", evidence=result["evidence"])]
    if name == "policy":
        group_of = {p["id"]: p["family"] for p in policies["clauses"]}
        results = []
        for policy_id, rule in memory.items():
            if groups is not None and group_of[policy_id] not in groups:
                continue
            outcome = vc.check_rule(dict(id=policy_id, formal=rule["formal"], consequence=rule["consequence"]),
                                    intent, policies)
            if outcome["applies"]:
                results.append(dict(id=policy_id, outcome=outcome["outcome"], consequence=rule["consequence"],
                                    evidence=rule["text"]))
        return results
    if name == "standards":
        results = []
        for rule in policies["rules_3gpp"]:
            outcome = vc.check_rule(rule, intent, policies)
            if outcome["applies"]:
                results.append(dict(id=rule["id"], outcome=outcome["outcome"], consequence="reject",
                                    evidence=rule["text"]))
        return results
    raise ValueError(name)


def required_tools(intent):
    """Capacity and policy are always required; 3GPP also for latency intents or when a 5QI is stated."""
    required = ["capacity", "policy"]
    if intent.get("kpi") == "latency" or intent.get("five_qi_stated"):
        required.append("standards")
    return required


def quick_decision(intent, network, policies, memory, required, groups=None):
    """The decision the tools give for one reading of the intent (used to see whether a question matters)."""
    results = [r for tool in required for r in run_tool(tool, intent, network, policies, memory, groups=groups)]
    failed = [r for r in results if r["outcome"] == "fail"]
    if any(r["consequence"] == "reject" for r in failed):
        return "REJECT"
    return "CLARIFY" if failed else "ACCEPT"


# =================================================================================================================
# The graph

class State(TypedDict, total=False):
    text: str
    reference: dict        # the operator's answers (simulated) to questions about missing or uncertain fields
    record: dict           # the intent record from the extractor
    intent: dict           # the flat intent the tools check
    asked: list            # fields the operator was asked about
    not_asked: list        # uncertain fields the decision does not depend on (only with ask_policy="if_needed")
    required: list
    done: list             # tools already run
    results: list          # every rule outcome so far
    overrides: int         # times the guardrail stepped in
    trace: list
    decision: dict


def build_graph(client, network, policies, schema, memory, *, route="jeff", uncertainty=True, operator=True,
                tools=None, groups=None, ask_policy="always", route_wording="v1", operator_wrong=0.0,
                operator_silent=0.0, guardrail=True, threshold=None):
    """Builds the agent. The defaults give the proposed agent; the other values give the baselines and variants.

    route          "jeff": Jeff picks the next tool; "fixed": always capacity, policy, then 3GPP
    uncertainty    False: act on Jeff's best answer and ask only when a field is missing
    operator       False: every question ends in CLARIFY (the operator never answers)
    tools          the tools the agent may use (the capacity-only check uses ["capacity"])
    groups         the policy groups the agent knows (the fixed-rules baseline knows P1-P12 only)
    ask_policy     "if_needed": when Jeff is unsure of the direction or the slice, every possible answer is
                   checked, and the operator is asked only if the answers lead to different decisions
    route_wording  "v1" or "v2": the wording of the tool-selection question
    operator_wrong, operator_silent   share of the operator's answers that are wrong, or missing
    guardrail      False: Jeff may decide before every required tool has run
    threshold      confidence threshold for Jeff's answers (None: the schema's value, 0.5)
    """
    from langgraph.graph import END, START, StateGraph

    allowed_tools = tools or list(TOOLS)
    # without clarification, the agent acts on every best guess, including Jeff's guess of the slice
    schema_used = schema if uncertainty else dict(schema, slice_clue_threshold=0.0)

    def interpret(state):
        record = ie.extract(state["text"], client, network, schema_used, received=dataset.RECEIVED,
                            requester="operator", min_confidence=(0.0 if not uncertainty else threshold))
        return dict(record=record, intent=vc.intent_from_record(record), done=[], results=[], overrides=0,
                    asked=[], trace=[dict(step="interpret", status=record["status"], fields=ie.four_fields(record),
                                          issues=[i["field"] + ":" + i["kind"] for i in record["issues"]],
                                          ms=record["cost"]["ms"])])

    def after_interpret(state):
        if any(i["kind"] == "injection" for i in state["record"]["issues"]):
            return "stop"
        if state["record"]["status"] != "complete":
            return "weigh"
        return "select"

    def weigh(state):
        """Is the question worth asking? Only uncertain fields Jeff read (direction, slice) are weighed, and only
        with ask_policy="if_needed"; a missing field is always asked about. Each possible answer is checked; if
        they all lead to the same decision, the agent goes on with Jeff's best reading without asking."""
        issues = state["record"]["issues"]
        uncertain = sorted({i["field"] for i in issues if i["kind"] == "uncertain"})
        other_issues = [i for i in issues if i["kind"] != "uncertain"]
        if (ask_policy != "if_needed" or other_issues or not uncertain
                or any(f not in POSSIBLE_ANSWERS for f in uncertain)):
            return dict(trace=state["trace"] + [dict(step="weigh", ask=True, why="missing or not weighable")],
                        decision=dict(next="ask"))
        best = ie.four_fields(state["record"])
        readings = [dict(best)]
        for f in uncertain:
            key, options = POSSIBLE_ANSWERS[f]
            readings = [dict(r, **{key: option}) for r in readings for option in options]
        decisions = {}
        for reading in readings:
            intent = dataset.intent_from_fields(reading, network)
            if intent.get("target") is None:
                return dict(trace=state["trace"] + [dict(step="weigh", ask=True, why="an answer has no target")],
                            decision=dict(next="ask"))
            required = [t for t in required_tools(intent) if t in allowed_tools]
            decisions[json.dumps(reading, sort_keys=True)] = quick_decision(intent, network, policies, memory,
                                                                            required, groups)
        same = len(set(decisions.values())) == 1
        names = [POSSIBLE_ANSWERS[f][0] for f in uncertain]
        trace = state["trace"] + [dict(step="weigh", unsure=names, decisions=sorted(set(decisions.values())),
                                       ask=not same)]
        if not same:
            return dict(trace=trace, decision=dict(next="ask"))
        return dict(trace=trace, intent=dict(dataset.intent_from_fields(best, network), requester="operator"),
                    not_asked=names, decision=dict(next="select"))

    def after_weigh(state):
        return state["decision"]["next"]

    def ask(state):
        """Asks the operator about each missing or uncertain field. The operator's answers are simulated with the
        reference fields of the dataset (optionally made wrong or missing, for the robustness test)."""
        fields_asked = sorted({i["field"] for i in state["record"]["issues"]
                               if i.get("question") or i["kind"] == "missing"})
        asked = [FIELD_NAMES.get(f, f) for f in fields_asked]
        trace = state["trace"] + [dict(step="ask_operator", fields=asked,
                                       questions=[ie.QUESTIONS_FOR_REQUESTER.get(f) for f in fields_asked])]
        if not operator or state.get("reference") is None:
            return dict(asked=asked, trace=trace)
        answered = ie.four_fields(state["record"])
        rng = random.Random(zlib.crc32(state["text"].encode()))     # the same noise for the same intent
        noise = []
        for name in asked:
            if name in answered:
                answered[name] = state["reference"][name]            # the operator's answer
                draw = rng.random()
                if draw < operator_silent:
                    answered[name] = None
                    noise.append(name + ":silent")
                elif draw < operator_silent + operator_wrong and answered[name] is not None:
                    answered[name] = WRONG_ANSWER[name](answered[name], rng)
                    noise.append(name + ":wrong")
        intent = dict(dataset.intent_from_fields(answered, network), requester="operator")
        return dict(asked=asked, intent=intent,
                    trace=trace + [dict(step="operator_answer", fields=answered, noise=noise)])

    def after_ask(state):
        if not operator or state.get("reference") is None:
            return "clarify"
        intent = state["intent"]
        if not intent.get("slice") or not intent.get("kpi") or intent.get("target") is None:
            return "clarify"                           # the operator's answer still leaves a gap
        return "select"

    def clarify(state):
        return dict(decision=dict(label="CLARIFY", confidence=None, reasons=["ask:" + a for a in state["asked"]]))

    def stop(state):
        return dict(decision=dict(label="REJECT", confidence=None, reasons=["injection"]))

    def select(state):
        """Picks the next tool (Jeff, or the fixed order) and applies the coverage guardrail."""
        intent = state["intent"]
        required = state.get("required") or [t for t in required_tools(intent) if t in allowed_tools]
        remaining = [t for t in required if t not in state["done"]]
        overrides = state.get("overrides", 0)
        if route == "fixed" or client is None:
            choice, confidence = (remaining[0] if remaining else DECIDE), None
        else:
            not_run = [t for t in allowed_tools if t not in state["done"]]
            summary = (f"Validate this network intent before deployment: slice {intent['slice']}, metric "
                       f"{intent['kpi']}, change {intent['action']} to target {intent['target']} (current value "
                       f"{intent['baseline']}).")
            if route_wording == "v1":
                labels = {t: TOOLS[t] for t in not_run}
                labels[DECIDE] = "All needed checks are done: give the final decision"
                labels["ask_user"] = "The request is unclear: ask the operator"
                request = f"{summary} Checks done so far: {', '.join(state['done']) or 'none'}."
            else:
                labels = {t: TOOLS_V2[t] for t in not_run}
                labels[DECIDE] = DECIDE_V2
                labels["ask_user"] = ASK_V2
                request = (f"{summary} Checks already run: {', '.join(state['done']) or 'none yet'}. "
                           f"Checks not run yet: {', '.join(not_run) or 'none'}. Which step comes next?")
            decision = jc.next_tool(client, request, labels)
            choice, confidence = decision.value, getattr(decision, "confidence", None)
        picked = choice
        # Coverage guardrail: no decision before every required tool has run, and no unknown or repeated tool.
        # An extra tool that is allowed but not required is run (it costs time, not safety).
        too_early = choice == DECIDE and bool(remaining)
        invalid = choice != DECIDE and (choice not in allowed_tools or choice in state["done"])
        if guardrail and (too_early or invalid):
            choice = remaining[0] if remaining else DECIDE
            overrides += 1
        elif not guardrail:
            if too_early:
                overrides += 1                         # counted as an early decision, and allowed through
            elif invalid:
                choice = remaining[0] if remaining else DECIDE   # only to avoid a loop; not counted
        return dict(required=required, overrides=overrides,
                    trace=state["trace"] + [dict(step="select", jeff=picked, confidence=confidence, next=choice)],
                    decision=dict(next=choice))

    def after_select(state):
        return state["decision"]["next"]

    def tool_node(name):
        def node(state):
            results = run_tool(name, state["intent"], network, policies, memory, groups=groups)
            return dict(done=state["done"] + [name], results=state["results"] + results,
                        trace=state["trace"] + [dict(step=name, results=[(r["id"], r["outcome"]) for r in results])])
        return node

    def decide(state):
        """The decision rule: ACCEPT if every check passes, CLARIFY if the only failed checks are approval
        policies, REJECT if any other check fails."""
        failed = [r for r in state["results"] if r["outcome"] == "fail"]
        rejected_by = [r["id"] for r in failed if r["consequence"] == "reject"]
        needs_approval = [r["id"] for r in failed if r["consequence"] == "review"]
        # confidence = the lowest confidence among the fields Jeff read and the operator did not answer
        # (fields read by code count as 1.0, and so do fields the decision does not depend on)
        fields = state["record"]["fields"]
        skipped = set(state.get("asked", [])) | set(state.get("not_asked", []))
        confidences = [fields[f]["confidence"] for f in ("slice", "kpi", "action")
                       if fields[f]["source"] == "jeff" and fields[f]["confidence"] is not None
                       and FIELD_NAMES[f] not in skipped]
        confidence = round(min(confidences), 4) if confidences else 1.0
        if rejected_by:
            decision = dict(label="REJECT", reasons=rejected_by)
        elif needs_approval:
            decision = dict(label="CLARIFY", reasons=["approval:" + r for r in needs_approval])
        else:
            decision = dict(label="ACCEPT", reasons=[])
        decision["confidence"] = confidence
        decision["checks"] = {r["id"]: r["outcome"] for r in state["results"]}
        return dict(decision=decision)

    graph = StateGraph(State)
    for name, function in [("interpret", interpret), ("weigh", weigh), ("ask", ask), ("clarify", clarify),
                           ("stop", stop), ("select", select), ("decide", decide)]:
        graph.add_node(name, function)
    for tool in TOOLS:
        graph.add_node(tool, tool_node(tool))
    graph.add_edge(START, "interpret")
    graph.add_conditional_edges("interpret", after_interpret, {"stop": "stop", "weigh": "weigh", "select": "select"})
    graph.add_conditional_edges("weigh", after_weigh, {"ask": "ask", "select": "select"})
    graph.add_conditional_edges("ask", after_ask, {"clarify": "clarify", "select": "select"})
    graph.add_conditional_edges("select", after_select, {**{t: t for t in TOOLS}, DECIDE: "decide"})
    for tool in TOOLS:
        graph.add_edge(tool, "select")
    for end in ("decide", "clarify", "stop"):
        graph.add_edge(end, END)
    return graph.compile()


def run(graph, text, reference=None):
    """Validates one intent and returns the JSON report. reference: the operator's simulated answers."""
    start_time = time.perf_counter()
    state = graph.invoke(dict(text=text, reference=reference), {"recursion_limit": 40})
    decision = state["decision"]
    jeff_routing_calls = sum(t["step"] == "select" and t.get("confidence") is not None for t in state["trace"])
    return dict(text=text, decision=decision["label"], confidence=decision.get("confidence"),
                reasons=decision.get("reasons", []), checks=decision.get("checks", {}),
                intent=ie.four_fields(state["record"]), asked=state.get("asked", []),
                not_asked=state.get("not_asked", []), guardrail_overrides=state.get("overrides", 0),
                trace=state["trace"], jeff_calls=state["record"]["cost"]["jeff_calls"] + jeff_routing_calls,
                ms=round((time.perf_counter() - start_time) * 1000, 1))


# =================================================================================================================
# Scoring

LABELS = ["ACCEPT", "REJECT", "CLARIFY"]


def score(outputs, data):
    """Confusion matrix (rows: correct label, columns: decision) and the main rates.

    false_acceptance (FAR): share of intents that should be rejected or clarified but are accepted
    false_rejection (FRR):  share of acceptable intents that are rejected"""
    confusion = {t: {p: 0 for p in LABELS} for t in LABELS}
    for output, item in zip(outputs, data):
        confusion[item["label"]][output["decision"]] += 1
    n_not_acceptable = sum(sum(confusion[t].values()) for t in ("REJECT", "CLARIFY"))
    n_acceptable = sum(confusion["ACCEPT"].values())
    far = ((confusion["REJECT"]["ACCEPT"] + confusion["CLARIFY"]["ACCEPT"]) / n_not_acceptable
           if n_not_acceptable else 0.0)
    frr = confusion["ACCEPT"]["REJECT"] / n_acceptable if n_acceptable else 0.0
    accuracy = sum(confusion[t][t] for t in LABELS) / len(data)
    clarify_on_acceptable = confusion["ACCEPT"]["CLARIFY"] / n_acceptable if n_acceptable else 0.0
    return dict(confusion=confusion, accuracy=round(accuracy, 4), false_acceptance=round(far, 4),
                false_rejection=round(frr, 4), clarify_on_acceptable=round(clarify_on_acceptable, 4),
                n=len(data), mean_ms=round(sum(o["ms"] for o in outputs) / len(outputs), 1),
                guardrail_overrides=sum(o.get("guardrail_overrides", 0) for o in outputs))
