"""Compare keyword retrieval and smaller RAG chunks."""

import os
import re
import glob
import pandas as pd
import chromadb
import mock_llm

from rag_policy_assistant import (
    chunk_text,
    create_embedding_function,
    answer_question,
    FALLBACK,
    SIMILARITY_THRESHOLD
)


POLICY_DIR = "data/policies"
EVAL_FILE = "data/raw/policy_eval.csv"

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "i", "my", "me", "myself", "it", "to", "of",
    "in", "on", "at", "for", "and", "or", "but",
    "can", "does", "do", "what", "when", "how",
    "who", "which", "if", "will", "would", "could",
    "should", "be", "been", "being", "has", "have",
    "had", "get", "got", "this", "that", "these",
    "those", "with", "from", "by", "after", "before",
    "once", "back", "up", "my", "company"
}


def tokenize(text):
    """Convert text into meaningful lowercase words."""

    words = set(re.findall(r"\b[a-z0-9]+\b", text.lower()))

    return words - STOP_WORDS


def keyword_baseline(question, policy_documents):
    """Rank policy documents using keyword overlap."""

    question_words = tokenize(question)

    scores = []

    for source, text in policy_documents.items():

        document_words = tokenize(text)

        overlap = question_words.intersection(document_words)

        scores.append({
            "source": source,
            "score": len(overlap)
        })

    scores.sort(
        key=lambda item: (-item["score"], item["source"])
    )

    return scores[0]["source"]


def load_policy_documents():

    documents = {}

    for path in sorted(
        glob.glob(os.path.join(POLICY_DIR, "*.txt"))
    ):

        source = os.path.basename(path)

        with open(path, "r", encoding="utf-8") as file:
            documents[source] = file.read()

    return documents


def run_keyword_experiment(eval_df, policy_documents):

    print("\nKEYWORD BASELINE")
    print("----------------")

    correct = 0
    answerable = 0

    for _, row in eval_df.iterrows():

        expected_file = row["expected_file"]

        if pd.isna(expected_file):
            continue

        answerable += 1

        predicted = keyword_baseline(
            row["question"],
            policy_documents
        )

        if predicted == expected_file:
            correct += 1

    print("Answerable questions:", answerable)
    print("Correct keyword retrieval:", correct, "/", answerable)

    print(
        "Keyword baseline accuracy:",
        round(correct / answerable * 100, 2),
        "%"
    )

    return correct


def build_small_chunk_collection():

    print("\nBUILDING SMALL-CHUNK VECTOR DATABASE")
    print("------------------------------------")

    client = chromadb.Client()

    embedding_function = create_embedding_function()

    collection = client.create_collection(
        name="tataplay_small_chunks",
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    ids = []
    metadatas = []

    policy_files = sorted(
        glob.glob(os.path.join(POLICY_DIR, "*.txt"))
    )

    total_chunks = 0

    for path in policy_files:

        source = os.path.basename(path)

        with open(path, "r", encoding="utf-8") as file:
            text = file.read()

        chunks = chunk_text(
            text,
            size=200,
            overlap=30
        )

        print(source, ":", len(chunks), "chunks")

        for number, chunk in enumerate(chunks):

            documents.append(chunk)

            ids.append(
                f"small_{source}_{number}"
            )

            metadatas.append({
                "source": source,
                "chunk": number
            })

            total_chunks += 1

    collection.add(
        documents=documents,
        ids=ids,
        metadatas=metadatas
    )

    print("\nTotal small chunks:", total_chunks)

    return collection


def retrieve_small(collection, question, k=3):

    results = collection.query(
        query_texts=[question],
        n_results=k
    )

    retrieved = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        retrieved.append({
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "similarity": 1 - distance,
            "text": document
        })

    return retrieved


def run_small_chunk_experiment(eval_df, collection):

    print("\nSMALL-CHUNK RAG EVALUATION")
    print("--------------------------")

    top3_correct = 0
    grounded_correct = 0
    unanswerable_fallback = 0

    mock_llm.reset()

    results = []

    for _, row in eval_df.iterrows():

        question = row["question"]
        expected_file = row["expected_file"]

        retrieved = retrieve_small(
            collection,
            question,
            k=3
        )

        sources = [
            item["source"] for item in retrieved
        ]

        top1_similarity = (
            retrieved[0]["similarity"]
            if retrieved else 0
        )

        is_answerable = pd.notna(expected_file)

        top3_match = (
            is_answerable
            and expected_file in sources
        )

        if top3_match:
            top3_correct += 1

        answer = answer_question(
            question,
            retrieved
        )

        if is_answerable:

            if answer != FALLBACK:
                grounded_correct += 1

        else:

            if answer == FALLBACK:
                unanswerable_fallback += 1

        results.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": sources[0] if sources else None,
            "top1_similarity": round(top1_similarity, 4),
            "top3_match": bool(top3_match),
            "answer": answer,
            "grounded": answer != FALLBACK
        })

    answerable_count = eval_df["expected_file"].notna().sum()

    unanswerable_count = len(eval_df) - answerable_count

    print("Total chunks: 25")
    print(
        "Top-3 retrieval:",
        top3_correct,
        "/",
        answerable_count
    )

    print(
        "Answerable questions answered:",
        grounded_correct,
        "/",
        answerable_count
    )

    print(
        "Unanswerable fallback responses:",
        unanswerable_fallback,
        "/",
        unanswerable_count
    )

    output_path = "outputs/rag_small_chunk_eval.csv"

    pd.DataFrame(results).to_csv(
        output_path,
        index=False
    )

    print("\nSaved:", output_path)

    return top3_correct, grounded_correct


def main():

    print("RAG EXPERIMENT COMPARISON")
    print("=========================")

    eval_df = pd.read_csv(EVAL_FILE)

    policy_documents = load_policy_documents()

    # Experiment 1: Keyword baseline.
    keyword_correct = run_keyword_experiment(
        eval_df,
        policy_documents
    )

    # Experiment 2: Smaller chunks.
    collection = build_small_chunk_collection()

    small_top3, small_grounded = run_small_chunk_experiment(
        eval_df,
        collection
    )

    print("\nEXPERIMENT SUMMARY")
    print("------------------")

    print("Keyword baseline:", keyword_correct, "/ 12")
    print("Small chunk top-3:", small_top3, "/ 12")
    print("Small chunk grounded answers:", small_grounded, "/ 12")

    print("\nExperiments completed.")


if __name__ == "__main__":
    main()