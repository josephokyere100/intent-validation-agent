"""Tables and figures for the paper, built from a saved results file (results/agent_test_*.json).

    import report as rp
    rp.main_table(scores, outputs)              # Table II: the agent and the four baselines
    rp.tool_selection_table(scores, outputs)    # Table III: fixed tool order and no coverage guardrail
    rp.operator_table(scores)                   # Table IV: operator errors
    rp.ablation_table(scores, outputs)          # every variant of the agent
    rp.unseen_policy_table(outputs, data)       # intents that break the four minimum-service policies
    rp.states_table(per_state)                  # the 12 ColO-RAN network states
    rp.fig_confusion(scores, ["Agent", "S3 LLM agent (Qwen3-8B)"], "results/figures/confusion_test")   # Fig. 2
    rp.fig_tradeoff(curve, "results/figures/tradeoff_test")                                        # Fig. 3
    rp.fig_states(per_state, "results/figures/states_test")                                        # Fig. 4

Every table is a pandas DataFrame and can be written to LaTeX with save_latex(). Figures are saved as PDF and PNG.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

LABELS = ["ACCEPT", "REJECT", "CLARIFY"]
NAMES = {                                   # system key in the results -> name in the paper
    "Agent": "Proposed agent",
    "S1 capacity only": "Capacity-only check",
    "S2 static rules (P1-P12)": "Fixed rules",
    "S7 no uncertainty": "Agent without clarification",
    "S3 LLM agent (Qwen3-8B)": "LLM agent (Qwen3-8B)",
    "S6 fixed order": "Fixed tool order",
    "Agent, no guardrail": "Without coverage guardrail",
    "Agent, asks only if it changes the decision": "Asks only if the decision changes",
    "Agent, routing wording v2": "Alternative tool-selection wording",
    "Agent, operator wrong 10%": "Operator answers wrong in 10% of cases",
    "Agent, operator silent 10%": "Operator does not answer in 10% of cases",
    "Agent, no operator answers": "Operator never answers",
}
MAIN = ["Agent", "S1 capacity only", "S2 static rules (P1-P12)", "S7 no uncertainty", "S3 LLM agent (Qwen3-8B)"]
TOOL_SELECTION = ["Agent", "S6 fixed order", "Agent, no guardrail"]
ABLATIONS = ["Agent", "S6 fixed order", "Agent, no guardrail", "Agent, asks only if it changes the decision",
             "Agent, operator wrong 10%", "Agent, operator silent 10%", "Agent, no operator answers"]
OPERATOR = {"Agent": "All correct", "Agent, operator wrong 10%": "10% wrong",
            "Agent, operator silent 10%": "10% missing", "Agent, no operator answers": "None"}
UNSEEN = ("P13", "P14", "P15", "P16")      # minimum-service policies, not covered by the fixed rules
STATE_SYSTEMS = {"Agent": ("Jeff agent", "#2a78d6", "o"),           # Fig. 4: name, colour and marker
                 "S2 static rules (P1-P12)": ("Fixed rules", "#eb6834", "s"),
                 "S7 no uncertainty": ("Jeff agent w/o clarification", "#1baf7a", "^")}

# colours (blue and orange pass the colour-vision checks on a light background)
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
                     "ytick.color": INK_2, "text.color": INK, "axes.linewidth": 0.6, "savefig.dpi": 300})


# ---------------------------------------------------------------------------------------------------------------
# Tables

def automation(outputs):
    """Share of intents the agent settles alone: ACCEPT or REJECT with no question to the operator."""
    return sum(o["decision"] in ("ACCEPT", "REJECT") and not o["asked"] for o in outputs) / len(outputs)


def escalation(outputs):
    """Escalation rate: share of intents for which the operator is asked a question or that end in CLARIFY."""
    return sum(not (o["decision"] in ("ACCEPT", "REJECT") and not o["asked"]) for o in outputs) / len(outputs)


def _row(key, score, outputs):
    return {"System": NAMES.get(key, key), "Accuracy (%)": 100 * score["accuracy"],
            "FAR (%)": 100 * score["false_acceptance"], "FRR (%)": 100 * score["false_rejection"],
            "Escalation (%)": 100 * escalation(outputs), "Time per intent (ms)": score["mean_ms"]}


def _table(keys, scores, outputs):
    rows = [_row(key, scores[key], outputs[key]) for key in keys if key in scores]
    return pd.DataFrame(rows).set_index("System").round(1)


def main_table(scores, outputs):
    """Table II: the proposed agent against the four baselines."""
    return _table(MAIN, scores, outputs)


def tool_selection_table(scores, outputs):
    """Table III: the agent with a fixed tool order, and without the coverage guardrail."""
    return _table(TOOL_SELECTION, scores, outputs).drop(columns=["Escalation (%)"])


def ablation_table(scores, outputs):
    """Every variant of the agent: what each part contributes and how it copes with an imperfect operator."""
    return _table(ABLATIONS, scores, outputs)


def operator_table(scores):
    """Table IV: accuracy, FAR and FRR when the operator's answers are all correct, 10% wrong, 10% missing or
    never given."""
    rows = [{"Operator answers": name, "Accuracy (%)": 100 * scores[key]["accuracy"],
             "FAR (%)": 100 * scores[key]["false_acceptance"], "FRR (%)": 100 * scores[key]["false_rejection"]}
            for key, name in OPERATOR.items() if key in scores]
    return pd.DataFrame(rows).set_index("Operator answers").round(1)


def unseen_policy_table(outputs, data, keys=MAIN):
    """Intents whose correct decision depends on a minimum-service policy (not covered by the fixed rules)."""
    indices = [i for i, x in enumerate(data) if any(r.split(":")[-1] in UNSEEN for r in x.get("reasons", []))]
    rows = []
    for key in keys:
        if key not in outputs:
            continue
        outs = outputs[key]
        rows.append({"System": NAMES.get(key, key), "Intents": len(indices),
                     "Correct": sum(outs[i]["decision"] == data[i]["label"] for i in indices),
                     "Wrongly accepted": sum(outs[i]["decision"] == "ACCEPT" for i in indices)})
    return pd.DataFrame(rows).set_index("System")


def states_table(per_state, keys=("Agent", "S1 capacity only", "S2 static rules (P1-P12)", "S7 no uncertainty")):
    """FAR and accuracy across the 12 network states: lowest, highest and mean."""
    rows = []
    for key in keys:
        far = [100 * r[key]["far"] for r in per_state]
        accuracy = [100 * r[key]["acc"] for r in per_state]
        rows.append({"System": NAMES.get(key, key), "FAR min (%)": min(far), "FAR max (%)": max(far),
                     "FAR mean (%)": sum(far) / len(far), "Accuracy min (%)": min(accuracy),
                     "Accuracy max (%)": max(accuracy)})
    return pd.DataFrame(rows).set_index("System").round(1)


def save_latex(table, path, caption, label):
    """Writes a table as a LaTeX table (% signs escaped) and returns the path."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(table.rename(columns=lambda c: c.replace("%", r"\%"))
                .to_latex(float_format="%.1f", caption=caption, label=label, position="!t"))
    return path


# ---------------------------------------------------------------------------------------------------------------
# Figures

def _save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", bbox_inches="tight")
    return path + ".pdf"


def fig_confusion(scores, keys, path):
    """Fig. 2: confusion matrices side by side. Rows are the correct decision, columns the system's decision. Each
    cell shows the count and the share of its row."""
    keys = [k for k in keys if k in scores]
    fig, axes = plt.subplots(1, len(keys), figsize=(2.45 * len(keys), 2.0), squeeze=False)
    names = ["Accept", "Reject", "Clarify"]
    for ax, key in zip(axes[0], keys):
        confusion = scores[key]["confusion"]
        for i, true in enumerate(LABELS):
            row_total = sum(confusion[true].values()) or 1
            for j, decided in enumerate(LABELS):
                share = confusion[true][decided] / row_total
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=plt.cm.Blues(0.08 + 0.8 * share),
                                           edgecolor="white", linewidth=2))
                ax.text(j, i, f"{confusion[true][decided]}\n{100 * share:.0f}%", ha="center", va="center",
                        fontsize=7, color="white" if share > 0.55 else INK)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(names, fontsize=7)
        ax.set_yticks(range(3))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xlabel("Decision")
        ax.set_title(NAMES.get(key, key), fontsize=8)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0][0].set_ylabel("Correct decision")
    fig.tight_layout()
    out = _save(fig, path)
    plt.show()
    return out


def fig_tradeoff(curve, path, chosen=0.5):
    """Fig. 3: FAR against escalation rate as the confidence threshold varies; each point is one threshold."""
    points = sorted((float(t), v) for t, v in curve.items())
    x = [100 * (1 - v["auto"]) for _, v in points]
    y = [100 * v["far"] for _, v in points]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    ax.plot(x, y, color=BLUE, linewidth=1.5, zorder=2)
    ax.scatter(x, y, s=22, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3)
    for (threshold, _), xi, yi in zip(points, x, y):
        selected = abs(threshold - chosen) < 1e-9
        if selected:
            ax.scatter([xi], [yi], s=60, facecolor="none", edgecolor=ORANGE, linewidth=1.5, zorder=4)
        ax.annotate(f"{threshold:.1f}" + (" (selected)" if selected else ""), (xi, yi), textcoords="offset points",
                    xytext=(4, 4), fontsize=7, color=INK if selected else INK_2)
    ax.set_xlabel("Escalation rate (%)")
    ax.set_ylabel("False acceptance rate (%)")
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylim(bottom=0)
    ax.set_xlim(right=max(x) + 0.12 * (max(x) - min(x) + 1))
    fig.tight_layout()
    out = _save(fig, path)
    plt.show()
    return out


def fig_states(per_state, path, systems=STATE_SYSTEMS):
    """Fig. 4: FAR in each ColO-RAN network state, from the lightest to the heaviest load."""
    states = sorted(per_state, key=lambda r: r["load"])
    x = list(range(1, len(states) + 1))
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    for key, (name, colour, marker) in systems.items():
        y = [100 * r[key]["far"] for r in states]
        ax.plot(x, y, color=colour, linewidth=1.5, marker=marker, markersize=4, markeredgecolor="white",
                markeredgewidth=0.8, label=name, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{i}" for i in x], fontsize=6.5)
    ax.set_xlabel("Network state (increasing load)")
    ax.set_ylabel("False acceptance rate (%)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, handlelength=1.6,
              columnspacing=1.0)
    fig.tight_layout()
    out = _save(fig, path)
    plt.show()
    return out
