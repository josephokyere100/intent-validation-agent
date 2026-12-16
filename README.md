# Agentic AI for Intent Validation in Intent-Based Networks Using Decision Models

Code, data and results for the paper *Agentic AI for Intent Validation in Intent-Based Networks (IBNs) Using
Decision Models* (Joseph Kwabena Fosu Okyere, Advanced Edge Computing final project, University of Calgary, 2026).

An operator writes an intent in plain text, such as *"Increase the eMBB downlink throughput by 20%"*. Before the
intent reaches the network, the agent checks it and returns **Accept**, **Reject** or **Clarify** with a JSON
report. A decision model, [Jeff](https://github.com/firelex/jeff), interprets the intent and gives a probability
for every answer, without any fine-tuning. When a field is missing or Jeff is unsure of it, the agent asks the
operator instead of guessing. Rule-based tools then check the intent against slice capacity (from the ColO-RAN
dataset), operator policies and 3GPP 5QI rules.

## Results on the 628 test intents (Table II)

| System | Accuracy (%) | FAR (%) | FRR (%) | Escalation (%) | Time per intent (ms) |
|---|---:|---:|---:|---:|---:|
| **Jeff agent** | **99.0** | **0.9** | 0.0 | 59.4 | 96 |
| Capacity-only check | 69.9 | 54.6 | 0.0 | 54.5 | 78 |
| Fixed rules | 92.4 | 13.7 | 0.0 | 59.4 | 96 |
| Jeff agent without clarification | 90.6 | 10.5 | 0.0 | 30.1 | 99 |
| LLM agent (Qwen3-8B) | 70.2 | 10.8 | 11.6 | 32.0 | 9216 |

FAR (false acceptance rate) is the share of intents that should be rejected or clarified but are accepted. FRR
(false rejection rate) is the share of acceptable intents that are rejected. Escalation is the share of intents
for which the operator is asked a question or that end in Clarify. All tables and figures of the paper can be
rebuilt from `results/` with `notebooks/4_tables_and_figures.ipynb`, without a GPU.

## How the agent works

The agent is a LangGraph state graph (`src/agent.py`). The numbers match Fig. 1 of the paper.

1. **Read the intent.** Rule-based code reads the percentage p, a named slice and any unit. Jeff always predicts the
   direction d, and predicts the metric m and the slice s only when the text does not state them. Jeff also screens
   the text for prompt injection.
2. **Check the fields.** A field is unclear when it is missing, or when Jeff's confidence is below 0.5.
3. **Ask the operator** about each unclear field. If the operator does not answer, the decision is Clarify.
4. **Compute the target** x' = x(1 + dp/100), where x is the current value of m on slice s.
5. **Run the validation tools.** Jeff picks the next tool, and a coverage guardrail runs any required tool that is
   still missing. The tools are capacity (always), operator policy (always) and 3GPP (for latency intents).
6. **Apply the decision rule.** Accept if every check passes, Clarify if the only failed checks are approval
   policies, and Reject if any other check fails.

Jeff translates each operator policy written in plain text into a rule once, before any intent is validated
(`src/policy_translator.py`). From then on, every intent is checked against these rules in code, so no model ever
compares numbers.

## Repository layout

```
src/
  agent.py              the LangGraph agent, the baselines and variants (options of build_graph), and scoring
  intent_extractor.py   reads an intent: rule-based parser + Jeff's questions -> fields, issues and status
  jeff_client.py        helpers for calling Jeff (custom questions, guard, tool-route, extract-check)
  policy_translator.py  operator policy in plain text -> a checkable rule (Jeff + code)
  validation_checks.py  the capacity check, the policy and 3GPP rule checks, and the answer key
  intent_dataset.py     checks, labels and splits the generated intents
  llm_agent.py          the LLM agent baseline (ReAct style, same tools, no guardrail)
  network_model.py      builds the network model and the policies from ColO-RAN reference values
  coloran_data.py       reads the ColO-RAN dataset: reference values and the 12 network states
  injection_intents.py  builds the prompt-injection test intents
  report.py             tables and figures of the paper

notebooks/
  1_prepare_coloran.ipynb      CPU   rebuilds the ColO-RAN files in data/ (optional: they are included)
  2_evaluate_agent.ipynb       GPU   Jeff agent, baselines, threshold curve, injection, network states
  3_llm_agent.ipynb            GPU   the LLM agent (Qwen3-8B), run in its own session
  4_tables_and_figures.ipynb   CPU   Tables II-IV and Figs. 2-4 from the saved results

data/
  intents_raw.jsonl, intents_extra.jsonl            the 1,050 generated intents
  intents_dev/calib/test.jsonl                      the labelled splits
  intents_injection.jsonl                           20 prompt-injection attempts
  intent_schema.yaml                                Jeff's questions and the confidence thresholds
  network.json, policies.json                       network model (Table I) and the 16 policies + 3 3GPP rules
  network_states.json, coloran_reference.json       the 12 ColO-RAN network states and the reference values
  base_v0.5/                                        the earlier network and policy files network_model.py starts from

results/
  agent_test_20261122_0455_with_llm.json            every output and score of the test run (Jeff and LLM agents)
  table_main_test.tex, table_operator_test.tex      Tables II and IV
  figures/                                          Figs. 2-4 (PDF and PNG)
```

## Data

**Intents.** The intents were generated with Claude Opus 5.5 from a few-shot prompt, in the percentage format of
Habib et al. Each intent comes with its reference fields (slice, metric, direction, percentage), and about 20% leave
one field out on purpose. `intents_raw.jsonl` holds 1,000 intents. `intents_extra.jsonl` holds 50 more from the same
model, all latency increases on the URLLC and mMTC slices. `src/intent_dataset.py` checks every line, labels each
intent with the answer key (capacity, policies and 3GPP rules), and splits the 1,050 intents into three disjoint
sets with the same mix of outcomes:

| Split | Intents | Accept | Reject | Clarify | Used for |
|---|---:|---:|---:|---:|---|
| Development | 211 | 95 | 59 | 57 | wording of Jeff's questions |
| Calibration | 211 | 92 | 59 | 60 | the confidence thresholds |
| Test | 628 | 284 | 177 | 167 | the final evaluation, run once |

The splits were built on an earlier network model and then re-labelled for the ColO-RAN network
(`network_model.relabel_splits`), so every split keeps the same intents.

**Network model and states.** `network.json` is built from the medians of the ColO-RAN dataset (7 base stations, 42
users, three slices). The downlink capacity of each slice is C_s = N_s B r. ColO-RAN does not measure latency, and
its uplink is close to zero, so these values are modelled and marked in Table I. `network_states.json` holds 12
10-second measurement windows with loads from 6% to 42%. The ColO-RAN dataset itself is not included: it is
licensed under GPL-3.0 and `src/coloran_data.py` downloads it from
[its repository](https://github.com/wineslab/colosseum-oran-coloran-dataset).

**Policies.** `policies.json` holds 16 operator policies (P1-P16) and three 3GPP rules (R1-R3). P7 and P8 need the
operator's approval, so they lead to Clarify. P13-P16 set minimum service levels and are left out of the
fixed-rules baseline, to represent policies added after its rules were written.

## Running the code

**Without a GPU.** The rule-based parts run anywhere with Python 3.10 or later:

```bash
pip install -r requirements.txt
```

```python
import sys, yaml
sys.path.insert(0, "src")
import agent as ag, policy_translator as pt, validation_checks as vc

policies, network = vc.load_config("data/policies.json", "data/network.json")
schema = yaml.safe_load(open("data/intent_schema.yaml"))
memory, _ = ag.build_rule_memory(policies, truth=pt.true_translations(policies))
graph = ag.build_graph(None, network, policies, schema, memory)       # no Jeff: rule-based reading only
report = ag.run(graph, "Increase the eMBB downlink throughput by 20%.",
                reference=dict(slice="embb", metric="dl_throughput", direction="increase", change=20.0))
print(report["decision"], report["asked"], report["checks"])
# ACCEPT ['direction'] {'capacity': 'pass', 'P5': 'pass', 'P7': 'pass'}
```

Without Jeff, the direction cannot be read, so the agent asks the (simulated) operator for it. `reference` holds
the operator's answers.

**With Jeff (GPU).** Open the notebooks in Google Colab with a GPU runtime and run them in order 2, 3, 4. Each one
clones this repository in its first cell. Notebook 2 installs `jeff-sdk==1.4.0` and `jeff-runtime[cuda]==1.4.0`,
the versions used for the paper. On the first run, Jeff downloads its weights (about 1.9 GB) from Hugging Face.
The paper cites revision v1.3 of the weights (`mstrasser/jeff-base`). If that revision is no longer published,
a newer one may give slightly different numbers.

**Simulated operator.** There was no human operator in the experiments. The agent's questions are answered with
the reference fields of each intent. A field missing from the intent has no reference value, so its question goes
unanswered and the intent ends in Clarify.

## Citing

If you use this code, please cite the paper:

```
J. K. F. Okyere, "Agentic AI for Intent Validation in Intent-Based Networks (IBNs) Using Decision Models,"
Advanced Edge Computing final project, University of Calgary, 2026.
```
