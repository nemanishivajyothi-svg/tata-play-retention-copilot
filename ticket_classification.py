"""Classify support tickets using weak, zero-shot and few-shot prompts."""

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


LABELS = ["billing", "signal", "plan_change", "cancellation"]


def llm_function(prompt_value):
    """Convert LangChain messages and call the LLM client."""

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_mapping[message.type],
            "content": message.content
        }
        for message in prompt_value.to_messages()
    ]

    return call_llm(messages)


def build_few_shot_examples(examples):
    """Format examples in the exact format expected by mock_llm."""

    lines = []

    for _, row in examples.iterrows():
        lines.append(f"Ticket: {row['text']}")
        lines.append(f"Label: {row['label']}")

    return "\n".join(lines)


def run_classifier(system_prompt, tickets):
    """Classify tickets using a LangChain prompt and output parser."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    chain = prompt | llm_function | StrOutputParser()

    results = []

    for ticket in tickets:
        result = chain.invoke({"ticket": ticket})
        results.append(result.strip())

    return results


def calculate_metrics(predictions, actual):
    """Calculate valid labels, correct predictions and accuracy."""

    valid = sum(
        prediction in LABELS
        for prediction in predictions
    )

    correct = sum(
        prediction == true_label
        for prediction, true_label in zip(predictions, actual)
    )

    accuracy = correct / len(actual) * 100

    return valid, correct, accuracy


def main():
    """Run all three ticket classification experiments."""

    tickets_df = pd.read_csv("data/raw/tickets.csv")
    examples_df = pd.read_csv("data/raw/few_shot_examples.csv")

    # Remove unreadable tickets.
    readable = tickets_df[
        tickets_df["text"].notna()
        & (tickets_df["text"].str.strip() != "...")
    ].copy()

    readable = readable.reset_index(drop=True)

    tickets = readable["text"].tolist()
    actual = readable["true_category"].tolist()

    print("=" * 55)
    print("TATA PLAY TICKET CLASSIFICATION")
    print("=" * 55)

    print("Total tickets:", len(tickets_df))
    print("Readable tickets:", len(readable))
    print("Unreadable tickets:", len(tickets_df) - len(readable))

    # ------------------------------------------------
    # 1. WEAK PROMPT
    # ------------------------------------------------

    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

    mock_llm.reset()

    weak_results = run_classifier(
        weak_prompt,
        tickets
    )

    weak_valid, weak_correct, weak_accuracy = calculate_metrics(
        weak_results,
        actual
    )

    print("\n1. WEAK PROMPT")
    print("Valid labels:", weak_valid, "/", len(tickets))
    print("Correct predictions:", weak_correct)
    print("Accuracy:", round(weak_accuracy, 2), "%")

    # ------------------------------------------------
    # 2. STRONG ZERO-SHOT PROMPT
    # ------------------------------------------------

    zero_shot_prompt = """
TICKET CLASSIFIER

Role: You are an expert customer support ticket classifier.

Task: Read the customer support ticket and identify its main issue.

Allowed labels:
- billing
- signal
- plan_change
- cancellation

Return only the label.
Do not explain your answer.
Do not create new labels.
"""

    mock_llm.reset()

    zero_results = run_classifier(
        zero_shot_prompt,
        tickets
    )

    zero_valid, zero_correct, zero_accuracy = calculate_metrics(
        zero_results,
        actual
    )

    print("\n2. STRONG ZERO-SHOT PROMPT")
    print("Valid labels:", zero_valid, "/", len(tickets))
    print("Correct predictions:", zero_correct)
    print("Accuracy:", round(zero_accuracy, 2), "%")

    # ------------------------------------------------
    # 3. FEW-SHOT PROMPT
    # ------------------------------------------------

    formatted_examples = build_few_shot_examples(
        examples_df
    )

    few_shot_prompt = f"""
TICKET CLASSIFIER

Role: You are an expert customer support ticket classifier.

Task: Read the customer support ticket and identify its main issue.

Allowed labels:
- billing
- signal
- plan_change
- cancellation

Return only the label.
Do not explain your answer.
Do not create new labels.

Examples:
{formatted_examples}
"""

    mock_llm.reset()

    few_results = run_classifier(
        few_shot_prompt,
        tickets
    )

    few_valid, few_correct, few_accuracy = calculate_metrics(
        few_results,
        actual
    )

    print("\n3. FEW-SHOT PROMPT")
    print("Valid labels:", few_valid, "/", len(tickets))
    print("Correct predictions:", few_correct)
    print("Accuracy:", round(few_accuracy, 2), "%")

    # ------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------

    output = readable[
        ["ticket_id", "true_category"]
    ].copy()

    output["zero_shot"] = zero_results
    output["few_shot"] = few_results

    output.to_csv(
        "outputs/ticket_classification.csv",
        index=False
    )

    # ------------------------------------------------
    # SHOW INCORRECT FEW-SHOT PREDICTIONS
    # ------------------------------------------------

    wrong = output[
        output["few_shot"] != output["true_category"]
    ]

    print("\nINCORRECT FEW-SHOT PREDICTIONS")
    print(wrong.to_string(index=False))

    print("\nTotal incorrect predictions:", len(wrong))

    print("\nResults saved to:")
    print("outputs/ticket_classification.csv")

    print("\nClassification experiment completed!")


if __name__ == "__main__":
    main()