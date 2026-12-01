"""Extract and validate support tickets using Pydantic."""

import json
import pandas as pd
import mock_llm

from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import AIMessage, HumanMessage

from llm_client import call_llm


class TicketRecord(BaseModel):

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


def llm_function(prompt_value):

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_mapping[msg.type],
            "content": msg.content
        }
        for msg in prompt_value.to_messages()
    ]

    return call_llm(messages)


def demonstrate_validation():

    print("\nPYDANTIC VALIDATION DEMONSTRATION")

    # String "3" should convert to integer 3.
    record = TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency="3",
        wants_refund=True
    )

    print("\nString urgency:", record.urgency)
    print("Converted type:", type(record.urgency).__name__)

    # Urgency 9 should fail.
    try:
        TicketRecord(
            subscriber_id="TP00001",
            category="billing",
            urgency=9,
            wants_refund=True
        )

    except ValidationError as error:
        print("\nInvalid urgency:")

        for item in error.errors():
            print("Field:", item["loc"][0])
            print("Error type:", item["type"])

    # Category refund should fail.
    try:
        TicketRecord(
            subscriber_id="TP00001",
            category="refund",
            urgency=3,
            wants_refund=True
        )

    except ValidationError as error:
        print("\nInvalid category:")

        for item in error.errors():
            print("Field:", item["loc"][0])
            print("Error type:", item["type"])


def main():

    demonstrate_validation()

    tickets_df = pd.read_csv("data/raw/tickets.csv")

    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    system_prompt = """
TICKET EXTRACTOR

You are a customer support ticket extraction assistant.

Extract these fields from the ticket:
subscriber_id, category, urgency and wants_refund.

Allowed categories:
billing, signal, plan_change, cancellation, other.

Urgency must be an integer from 1 to 5.
If subscriber ID is missing, use null.
Return only valid JSON.

{format_instructions}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    # PydanticOutputParser chain.
    chain = prompt | llm_function | parser

    mock_llm.reset()

    results = []

    first_try_success = 0
    retry_success = 0
    manual_review = 0

    for _, row in tickets_df.iterrows():

        ticket_text = str(row["text"])

        result = None
        first_error = None
        bad_reply = None

        # FIRST ATTEMPT
        try:

            result = chain.invoke({
                "ticket": ticket_text
            })

            first_try_success += 1

        except Exception as error:

            first_error = str(error)
            bad_reply = getattr(error, "llm_output", None)

        # RETRY UP TO TWO TIMES
        if result is None and bad_reply is not None:

            conversation = prompt.invoke({
                "ticket": ticket_text
            }).to_messages()

            for attempt in range(2):

                conversation.append(
                    AIMessage(content=bad_reply)
                )

                conversation.append(
                    HumanMessage(
                        content=(
                            "VALIDATION ERROR: "
                            + first_error
                            + ". Correct the response and return valid JSON only."
                        )
                    )
                )

                role_mapping = {
                    "system": "system",
                    "human": "user",
                    "ai": "assistant"
                }

                messages = [
                    {
                        "role": role_mapping[msg.type],
                        "content": msg.content
                    }
                    for msg in conversation
                ]

                try:

                    bad_reply = call_llm(messages)

                    result = parser.parse(bad_reply)

                    retry_success += 1
                    break

                except Exception as error:

                    first_error = str(error)

                    # Preserve the latest response for the next retry.
                    bad_reply = locals().get("bad_reply")

        # PREPARE OUTPUT RECORD
        if result is not None:

            record = result.model_dump()
            record["ticket_id"] = row["ticket_id"]
            record["status"] = "valid"

        else:

            manual_review += 1

            record = {
                "ticket_id": row["ticket_id"],
                "subscriber_id": None,
                "category": "other",
                "urgency": None,
                "wants_refund": None,
                "status": "manual_review"
            }

        results.append(record)

    # SAVE JSONL FILE
    output_path = "outputs/ticket_extractions.jsonl"

    with open(output_path, "w", encoding="utf-8") as file:

        for record in results:
            file.write(json.dumps(record) + "\n")

    valid_records = [
        record for record in results
        if record["status"] == "valid"
    ]

    refund_count = sum(
        record["wants_refund"] is True
        for record in valid_records
    )

    null_subscriber_count = sum(
        record["subscriber_id"] is None
        for record in valid_records
    )

    print("\nTICKET EXTRACTION RESULTS")
    print("-------------------------")

    print("Total tickets:", len(tickets_df))
    print("Valid on first try:", first_try_success)
    print("Valid after retry:", retry_success)
    print("Manual review:", manual_review)
    print("Total valid:", len(valid_records))
    print("Wants refund:", refund_count)
    print("Null subscriber IDs:", null_subscriber_count)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()