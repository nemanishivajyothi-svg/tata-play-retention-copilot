"""
Tata Play Subscriber Retention and Support Copilot.

Generates validated retention briefs for the 15 highest-risk subscribers.
"""

import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import mock_llm

from pydantic import BaseModel, ValidationError

from src.features import build_features
from llm_client import call_llm

from rag_policy_assistant import (
    build_vector_database,
    retrieve
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATABASE_FILE = "data/tataplay.db"
MODEL_FILE = "outputs/churn_model.joblib"
PRIORITY_FILE = "outputs/retention_priority.csv"
SEGMENT_FILE = "outputs/segments.csv"

OUTPUT_FILE = "outputs/retention_briefs.jsonl"

AS_OF_DATE = "2026-03-31"

POLICY_QUERY = (
    "Tata Play retention offers for High churn risk subscribers: "
    "auto-renew setup call, 7 day grace extension, "
    "15 percent loyalty discount, free add-on pack for 2 months. "
    "Eligibility for Medium and Low risk subscribers."
)


# --------------------------------------------------
# PYDANTIC OUTPUT MODEL
# --------------------------------------------------

class RetentionBrief(BaseModel):

    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low"
    ]

    recommended_action: str

    policy_source: str


# --------------------------------------------------
# DATABASE FUNCTIONS
# --------------------------------------------------

def load_database_data():
    """Load subscriber and recharge data from SQLite."""

    connection = sqlite3.connect(DATABASE_FILE)

    try:

        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers",
            connection
        )

        recharges = pd.read_sql_query(
            "SELECT * FROM recharges",
            connection
        )

    finally:

        connection.close()

    return subscribers, recharges


def load_subscriber_facts(subscriber_id):
    """Read tenure and six-month failed recharge count."""

    cutoff = pd.Timestamp(AS_OF_DATE)

    start_date = cutoff - pd.DateOffset(months=6)

    connection = sqlite3.connect(DATABASE_FILE)

    try:

        query = """
        SELECT
            s.subscriber_id,
            s.tenure_months,

            COALESCE(
                SUM(
                    CASE
                        WHEN r.status = 'failed' THEN 1
                        ELSE 0
                    END
                ), 0
            ) AS failed_recharges_6m

        FROM subscribers s

        LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id

            AND r.recharge_date > ?
            AND r.recharge_date <= ?

        WHERE s.subscriber_id = ?

        GROUP BY
            s.subscriber_id,
            s.tenure_months
        """

        result = pd.read_sql_query(
            query,
            connection,
            params=(
                start_date.strftime("%Y-%m-%d"),
                cutoff.strftime("%Y-%m-%d"),
                subscriber_id
            )
        )

    finally:

        connection.close()

    if result.empty:

        raise ValueError(
            f"Subscriber not found: {subscriber_id}"
        )

    return result.iloc[0].to_dict()


# --------------------------------------------------
# RISK BAND
# --------------------------------------------------

def get_risk_band(probability):
    """Assign a risk category using churn probability."""

    if probability >= 0.40:
        return "High"

    elif probability >= 0.20:
        return "Medium"

    return "Low"


# --------------------------------------------------
# POLICY RETRIEVAL
# --------------------------------------------------

def get_policy_context(collection):
    """Retrieve the top three relevant policy chunks."""

    retrieved = retrieve(
        collection,
        POLICY_QUERY,
        k=3
    )

    if not retrieved:

        raise ValueError(
            "No policy documents were retrieved."
        )

    context_blocks = []

    for item in retrieved:

        context_blocks.append(
            f"[{item['source']}]\n{item['text']}"
        )

    context = "\n\n".join(context_blocks)

    sources = {
        item["source"]
        for item in retrieved
    }

    return context, sources


# --------------------------------------------------
# LLM RETENTION BRIEF
# --------------------------------------------------

def generate_retention_brief(
    facts,
    policy_context,
    policy_sources
):
    """Generate and validate one retention brief."""

    system_message = """
RETENTION BRIEF

You are a Tata Play subscriber retention assistant.

Use ONLY the supplied subscriber facts and policy context.

Rules:

1. Return valid JSON only.
2. Do not invent subscriber information.
3. Use the supplied risk band.
4. Recommend an action supported by the policy.
5. Include the exact policy filename as policy_source.
6. Do not offer retention discounts to Medium or Low risk subscribers.

Required JSON format:

{
    "subscriber_id": "TP00000",
    "risk_band": "High",
    "recommended_action": "Recommended action",
    "policy_source": "retention_offers_policy.txt"
}
"""

    facts_text = "\n".join(
        f"{key}: {value}"
        for key, value in facts.items()
    )

    user_message = f"""
FACTS:

{facts_text}

POLICY CONTEXT:

{policy_context}
"""

    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    last_error = None

    for attempt in range(3):

        response = ""

        try:

            response = call_llm(
                messages,
                temperature=0.0,
                max_tokens=300
            )

            cleaned = response.strip()

            # Remove optional Markdown JSON fences.
            if cleaned.startswith("```"):

                cleaned = (
                    cleaned
                    .replace("```json", "")
                    .replace("```", "")
                    .strip()
                )

            # Pydantic V2 JSON validation.
            brief = RetentionBrief.model_validate_json(
                cleaned
            )

            # Check subscriber consistency.
            if brief.subscriber_id != facts["subscriber_id"]:

                raise ValueError(
                    "Subscriber ID does not match."
                )

            # Check risk band consistency.
            if brief.risk_band != facts["risk_band"]:

                raise ValueError(
                    "Risk band does not match."
                )

            # Check policy source.
            if brief.policy_source not in policy_sources:

                raise ValueError(
                    "Policy source was not retrieved."
                )

            if not brief.recommended_action.strip():

                raise ValueError(
                    "Recommended action is empty."
                )

            return brief

        except (
            ValidationError,
            ValueError,
            json.JSONDecodeError
        ) as error:

            last_error = error

            print(
                f"Validation attempt {attempt + 1} failed: "
                f"{error}"
            )

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": (
                    user_message
                    + "\n\nVALIDATION ERROR: "
                    + str(error)
                    + "\nReturn corrected JSON only."
                )
            })

    raise RuntimeError(
        f"Could not generate valid brief for "
        f"{facts['subscriber_id']}: {last_error}"
    )


# --------------------------------------------------
# MAIN COPILOT FUNCTION
# --------------------------------------------------

def build_brief(subscriber_id):
    """
    Build one subscriber retention brief.

    1. Read subscriber information.
    2. Calculate six-month features.
    3. Rescore churn probability.
    4. Assign risk band.
    5. Retrieve subscriber segment.
    6. Retrieve policy context.
    7. Generate validated retention brief.
    """

    # Load database data.
    subscribers, recharges = load_database_data()

    # Build features using the shared feature builder.
    features = build_features(
        subscribers,
        recharges,
        as_of_date=AS_OF_DATE
    )

    subscriber_features = features[
        features["subscriber_id"] == subscriber_id
    ].copy()

    if subscriber_features.empty:

        raise ValueError(
            f"Subscriber not found in feature data: {subscriber_id}"
        )

    # Load trained churn model.
    model = joblib.load(MODEL_FILE)

    # Calculate churn probability.
    churn_probability = float(
        model.predict_proba(
            subscriber_features
        )[0][1]
    )

    # Load priority CSV.
    priority_df = pd.read_csv(
        PRIORITY_FILE
    )

    priority_row = priority_df[
        priority_df["subscriber_id"] == subscriber_id
    ]

    if priority_row.empty:

        raise ValueError(
            f"Subscriber missing from priority list: {subscriber_id}"
        )

    expected_probability = float(
        priority_row.iloc[0]["churn_probability"]
    )

    # Verify model probability to four decimal places.
    assert round(churn_probability, 4) == round(
        expected_probability, 4
    ), (
        f"Probability mismatch for {subscriber_id}: "
        f"model={churn_probability:.4f}, "
        f"priority={expected_probability:.4f}"
    )

    # Assign risk band.
    risk_band = get_risk_band(
        churn_probability
    )

    # Read subscriber segment.
    segments = pd.read_csv(
        SEGMENT_FILE
    )

    segment_row = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    if segment_row.empty:

        raise ValueError(
            f"Segment not found for {subscriber_id}"
        )

    segment_name = segment_row.iloc[0]["segment_name"]

    # Read database facts.
    database_facts = load_subscriber_facts(
        subscriber_id
    )

    # Handle missing recency.
    recency = subscriber_features.iloc[0]["recency_days"]

    if pd.isna(recency):

        recency = np.nan

    else:

        recency = float(recency)

    # Verify failed recharge count.
    failed_count = int(
        database_facts["failed_recharges_6m"]
    )

    feature_failed_count = int(
        subscriber_features.iloc[0]["n_failed_6m"]
    )

    assert failed_count == feature_failed_count, (
        "Failed recharge count mismatch."
    )

    # Prepare subscriber facts.
    facts = {

        "subscriber_id": subscriber_id,

        "risk_band": risk_band,

        "churn_probability": round(
            churn_probability, 4
        ),

        "tenure_months": int(
            database_facts["tenure_months"]
        ),

        "failed_recharges_6m": failed_count,

        "n_success_6m": int(
            subscriber_features.iloc[0]["n_success_6m"]
        ),

        "n_failed_6m": feature_failed_count,

        "recency_days": recency,

        "segment_name": segment_name,

        "predicted_next_recharge_inr": round(
            float(
                priority_row.iloc[0][
                    "predicted_next_recharge_inr"
                ]
            ),
            2
        ),

        "revenue_at_risk_inr": round(
            float(
                priority_row.iloc[0][
                    "revenue_at_risk_inr"
                ]
            ),
            2
        )
    }

    # Retrieve policy context.
    policy_context, policy_sources = get_policy_context(
        collection
    )

    # Generate validated retention brief.
    brief = generate_retention_brief(
        facts,
        policy_context,
        policy_sources
    )

    return brief


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    print("\nTATA PLAY RETENTION COPILOT")
    print("==========================")

    # Reset mock LLM call counter.
    mock_llm.reset()

    # Load 15 highest-risk subscribers.
    priority_df = pd.read_csv(
        PRIORITY_FILE
    )

    priority_subscribers = priority_df.head(15)

    print(
        "\nPriority subscribers:",
        len(priority_subscribers)
    )

    # Build policy vector database once.
    print("\nBuilding policy vector database...")

    collection = build_vector_database()

    # Create output directory.
    Path("outputs").mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    # Generate retention briefs.
    for _, row in priority_subscribers.iterrows():

        subscriber_id = row["subscriber_id"]

        print(
            f"\nProcessing {subscriber_id}..."
        )

        brief = build_brief(
            subscriber_id
        )

        result = (
            brief.model_dump()
            if hasattr(brief, "model_dump")
            else brief.dict()
        )

        results.append(result)

        print(
            "Risk band:",
            brief.risk_band
        )

        print(
            "Action:",
            brief.recommended_action
        )

        print(
            "Policy:",
            brief.policy_source
        )

    # Save JSON Lines output.
    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:

            file.write(
                json.dumps(result) + "\n"
            )

    # Create summary DataFrame.
    results_df = pd.DataFrame(results)

    print("\nRETENTION COPILOT SUMMARY")
    print("=========================")

    print(
        "Total briefs:",
        len(results_df)
    )

    print(
        "High risk:",
        (results_df["risk_band"] == "High").sum()
    )

    print(
        "Medium risk:",
        (results_df["risk_band"] == "Medium").sum()
    )

    print(
        "Low risk:",
        (results_df["risk_band"] == "Low").sum()
    )

    print("\nRECOMMENDED ACTIONS")

    print(
        results_df["recommended_action"].value_counts()
    )

    print("\nPOLICY SOURCES")

    print(
        results_df["policy_source"].value_counts()
    )

    print(
        "\nSaved:",
        OUTPUT_FILE
    )

    print("\nCOPILOT EXECUTION COMPLETED!")