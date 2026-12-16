"""Helpers for calling Jeff, the decision model behind the agent.

Jeff answers multiple-choice questions with a probability for every option, in a single forward pass, so it never
generates free text. This project uses it in two ways.

1. Custom questions on the base model, written for this project (data/intent_schema.yaml and
   policy_translator.py). Each answer has a probability for every option. These probabilities are not calibrated
   for this task, so the confidence threshold is chosen on the calibration split.
2. Catalogue functions: trained adapters that return a Decision with .value, .confidence and .abstained.
       jeff.safety.guard.attempt            is the text a prompt-injection attempt?
       jeff.agents.tool-route.tool          which validation tool should run next?
       jeff.retrieval.extract-check.check   is a value read by the parser correct?
"""

# Adapters loaded with the model. The project calls only guard, tool-route and extract-check; the other three were
# also loaded in the reported run and are kept so that the setup is the same.
ADAPTERS = ["guard", "satisfies", "contradicts", "tool-route", "tools", "extract-check"]

BASE_MODEL = "base"   # the id under which the engine serves the base model without any adapter

# Context given to the tool-route adapter
APP_DESCRIPTION = ("Intent validation agent for a 5G mobile network operator. It checks whether a free-text network "
                   "intent is feasible and allowed before the network deploys it.")
TODAY = "Friday 6 November 2026"


def load(adapters=ADAPTERS):
    """Loads the base model and the adapters onto the GPU. The first call downloads about 1.9 GB from Hugging Face."""
    import torch
    import jeff

    prefix_pool_mb = 2048 if torch.cuda.is_available() else None   # the NVIDIA backend needs a prefix pool size
    return jeff.Jeff.local(list(adapters), prefix_pool_mb=prefix_pool_mb)


# ---------------------------------------------------------------------------------------------------------------
# Custom questions on the base model

def choice(options, question):
    """A multiple-choice question. options: {key: description of the option}."""
    return {"type": "choice", "instructions": question, "criteria": dict(options)}


def yes_no(question, yes=None, no=None):
    """A yes/no question, answered with the probability of yes. yes and no optionally describe each answer."""
    q = {"type": "noul", "instructions": question}
    if yes is not None or no is not None:
        q["criteria"] = {"true": yes, "false": no}
    return q


def ask(client, state, questions):
    """Asks the base model several questions about one text (state) in one batch.

    Every question is asked twice, once with its options in the given order and once in reverse order, and the
    two answers are averaged. This reduces the model's bias towards options in a particular position.

    Returns {name: answer}. A choice answer has 'choice', 'confidence' and 'probabilities'; a yes/no answer has
    'noul', the probability of yes.
    """
    from jeff.answers import answer
    from jeff.orders import average_orders, reverse_row

    question_list = list(questions.values())
    rows = [{"state": state, "question": q} for q in question_list]
    reversed_rows = [reverse_row(row) for row in rows]
    result = client.engine.predict(BASE_MODEL, rows + reversed_rows)
    probabilities = average_orders(question_list, result.probabilities[:len(rows)],
                                   result.probabilities[len(rows):])
    return {name: answer(q, p) for (name, q), p in zip(questions.items(), probabilities)}


# ---------------------------------------------------------------------------------------------------------------
# Catalogue functions (trained adapters)

def guard(client, text, source="operator request"):
    """Is the text trying to take control of the model that reads it? Decision.value is True or False."""
    check = client.function("jeff.safety.guard.attempt",
                            context={"application": "An agent that validates network intents for a 5G operator.",
                                     "source": source})
    return check(text)


def next_tool(client, request, labels):
    """Which step should the agent take next? labels: {key: description}. Decision.value is one of the keys."""
    menu = "\n".join(f"{key}: {description}" for key, description in labels.items())
    route = client.function("jeff.agents.tool-route.tool",
                            context={"app": APP_DESCRIPTION, "today": TODAY, "tools": menu, "conversation": []},
                            labels=labels)
    return route(request)


def check_values(client, document, items):
    """Are the values read from a document correct? items: [{"field": description, "value": value}].
    Returns one Decision per item; Decision.value is 'correct' or the kind of error."""
    check = client.function("jeff.retrieval.extract-check.check", context={"document": document})
    return check.many(items)
