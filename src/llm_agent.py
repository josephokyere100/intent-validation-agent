"""The LLM agent baseline (ReAct style): an LLM with the same validation tools as the Jeff agent.

The LLM does everything the Jeff agent splits between Jeff and code: it reads the intent, decides whether to ask
the operator, chooses which tools to call and in what order, and gives the decision. The tools are the same
rule-based checks (capacity, operator policies, 3GPP), called with the slice, metric, direction and percentage the
LLM passes. There is no coverage guardrail: the LLM may decide before running every tool.

At each step the LLM writes one JSON object:
    {"action": "capacity_check" | "policy_check" | "standards_check",
     "args": {"slice": ..., "metric": ..., "direction": ..., "change": ...}}
    {"action": "ask_operator", "args": {"field": "slice" | "metric" | "direction" | "change"}}
    {"action": "final", "decision": "ACCEPT" | "REJECT" | "CLARIFY", "reasons": [...]}

generate(messages) -> text is supplied by the caller (Qwen3-8B with greedy decoding in the notebook), so this file
needs no GPU.
"""

import json
import re
import time

import intent_dataset as dataset
import validation_checks as vc

SLICES = ["embb", "urllc", "mmtc"]
METRICS = ["dl_throughput", "ul_throughput", "latency", "devices"]
DIRECTIONS = ["increase", "decrease"]
MAX_STEPS = 8

SYSTEM_PROMPT = """You validate network intents for a 5G radio access network before they are deployed.
The network has three slices: embb (phones, video, mobile broadband), urllc (robots, factories, vehicles, critical
control) and mmtc (IoT, meters, sensors). An intent asks to change ONE metric of ONE slice by a percentage.
To validate it you need four fields: slice (embb, urllc, mmtc), metric (dl_throughput, ul_throughput, latency,
devices), direction (increase, decrease) and change (the percentage, a number).

Tools:
- capacity_check(slice, metric, direction, change): can the slice deliver the requested value?
- policy_check(slice, metric, direction, change): does the request break an operator policy? Some policies need the
  operator's approval instead of rejecting.
- standards_check(slice, metric, direction, change): does a latency target respect the 3GPP packet delay budget of
  the slice's 5QI?
- ask_operator(field): ask the operator for a field that the request does not state or that you are unsure of.

Rules:
- Never guess a field. If the request does not state it, ask the operator. If the operator does not specify it
  either, the decision is CLARIFY.
- REJECT if any check fails. CLARIFY if a policy needs approval and nothing fails. ACCEPT only if all relevant checks
  pass.

Answer each step with ONE JSON object and nothing else, for example:
{"action": "capacity_check", "args": {"slice": "embb", "metric": "dl_throughput", "direction": "increase", "change": 20}}
{"action": "ask_operator", "args": {"field": "slice"}}
{"action": "final", "decision": "REJECT", "reasons": ["policy P5"]}"""


def _intent(args, network):
    """(flat intent, None) from the tool arguments, or (None, error message)."""
    slice_, metric, direction, change = (args.get(k) for k in ("slice", "metric", "direction", "change"))
    if slice_ not in SLICES or metric not in METRICS or direction not in DIRECTIONS:
        return None, "error: slice, metric or direction is not one of the allowed values"
    try:
        change = float(str(change).rstrip("%"))
    except (TypeError, ValueError):
        return None, "error: change must be a number"
    fields = dict(slice=slice_, metric=metric, direction=direction, change=change)
    return dataset.intent_from_fields(fields, network), None


def call_tool(name, args, network, policies):
    """The same rule-based checks the Jeff agent uses, with the LLM's arguments. Returns (observation, results)."""
    intent, error = _intent(args, network)
    if error:
        return error, []
    if name == "capacity_check":
        result = vc.capacity_check(intent, network)
        return (f"capacity: {result['outcome']} ({result['evidence']})",
                [dict(id="capacity", outcome=result["outcome"], consequence="reject")])
    rules = policies["clauses"] if name == "policy_check" else policies["rules_3gpp"]
    results, lines = [], []
    for rule in rules:
        outcome = vc.check_rule(rule, intent, policies)
        if outcome["applies"]:
            consequence = rule.get("consequence", "reject")
            results.append(dict(id=rule["id"], outcome=outcome["outcome"], consequence=consequence))
            approval_note = " (needs approval)" if outcome["outcome"] == "fail" and consequence == "review" else ""
            lines.append(f"{rule['id']}: {outcome['outcome']}{approval_note} - {rule['text']}")
    return ("\n".join(lines) or "no rule applies to this request"), results


def parse(text):
    """The first complete JSON object in the LLM's answer, or None."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    raw = m.group(0)
    for end in range(len(raw), 0, -1):
        if raw[end - 1] != "}":
            continue
        try:
            return json.loads(raw[:end])
        except json.JSONDecodeError:
            continue
    return None


def run(generate, text, network, policies, reference=None):
    """Validates one intent. reference: the operator's simulated answers. Returns the JSON report."""
    start_time = time.perf_counter()
    messages = [dict(role="system", content=SYSTEM_PROMPT), dict(role="user", content=f"Request: {text}")]
    trace, asked, results, llm_calls = [], [], [], 0
    decision, reasons = "CLARIFY", ["no final answer"]
    for _ in range(MAX_STEPS):
        answer = generate(messages)
        llm_calls += 1
        messages.append(dict(role="assistant", content=answer))
        step = parse(answer)
        if not step or "action" not in step:
            observation = "error: answer with one JSON object as in the examples"
            trace.append(dict(step="unparsed", text=answer[:200]))
        elif step["action"] == "final":
            label = str(step.get("decision", "")).upper()
            decision = label if label in ("ACCEPT", "REJECT", "CLARIFY") else "CLARIFY"
            reasons = step.get("reasons", [])
            trace.append(dict(step="final", decision=decision))
            break
        elif step["action"] == "ask_operator":
            field = (step.get("args") or {}).get("field")
            asked.append(field)
            value = None if reference is None else reference.get(field)
            observation = f"operator: {field} = {value}" if value is not None else \
                f"operator: the {field} is not specified"
            trace.append(dict(step="ask_operator", field=field, answer=value))
        elif step["action"] in ("capacity_check", "policy_check", "standards_check"):
            observation, step_results = call_tool(step["action"], step.get("args") or {}, network, policies)
            results += step_results
            trace.append(dict(step=step["action"], args=step.get("args"),
                              results=[(r["id"], r["outcome"]) for r in step_results]))
        else:
            observation = "error: unknown action"
            trace.append(dict(step="unknown", action=step.get("action")))
        messages.append(dict(role="user", content=f"Observation: {observation}"))
    return dict(text=text, decision=decision, reasons=reasons, asked=asked, not_asked=[], guardrail_overrides=0,
                checks={r["id"]: r["outcome"] for r in results}, trace=trace, llm_calls=llm_calls,
                ms=round((time.perf_counter() - start_time) * 1000, 1))
