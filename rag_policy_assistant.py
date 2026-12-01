"""RAG-based policy assistant using ChromaDB and an LLM."""

import os
import glob
import pandas as pd
import chromadb
import mock_llm

from chromadb.utils import embedding_functions
from llm_client import call_llm


POLICY_DIR = "data/policies"
EVAL_FILE = "data/raw/policy_eval.csv"
OUTPUT_FILE = "outputs/rag_eval.csv"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 3
SIMILARITY_THRESHOLD = 0.32

FALLBACK = "I don't have enough information to answer that."


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks."""

    chunks = []
    start = 0

    while start + overlap < len(text):

        end = min(start + size, len(text))

        chunks.append(text[start:end])

        if end == len(text):
            break

        start += size - overlap

    return chunks


def create_embedding_function():
    """Create the Sentence Transformers embedding function."""

    try:

        embedding_function = (
            embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        )

        print("Embedding model: all-MiniLM-L6-v2")

        return embedding_function

    except Exception as error:

        print("Sentence Transformers initialization failed:")
        print(error)

        print("Trying ONNX MiniLM embedding model...")

        embedding_function = (
            embedding_functions.DefaultEmbeddingFunction()
        )

        print("Embedding model: ChromaDB default ONNX embedding")

        return embedding_function


def build_vector_database():
    """Read policies, chunk documents and create ChromaDB."""

    client = chromadb.Client()

    embedding_function = create_embedding_function()

    collection = client.create_collection(
        name="tataplay_policies",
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

    for file_path in policy_files:

        source = os.path.basename(file_path)

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        chunks = chunk_text(
            text,
            size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP
        )

        print(f"{source}: {len(chunks)} chunks")

        for chunk_number, chunk in enumerate(chunks):

            documents.append(chunk)

            ids.append(
                f"{source}_chunk_{chunk_number}"
            )

            metadatas.append({
                "source": source,
                "chunk": chunk_number
            })

            total_chunks += 1

    collection.add(
        documents=documents,
        ids=ids,
        metadatas=metadatas
    )

    print("\nVector database created successfully.")
    print("Policy documents:", len(policy_files))
    print("Total chunks:", total_chunks)

    return collection


def retrieve(collection, query, k=3):
    """Retrieve relevant policy chunks using cosine similarity."""

    results = collection.query(
        query_texts=[query],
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


def answer_question(question, retrieved):
    """Generate an answer using retrieved policy context."""

    if not retrieved:
        return FALLBACK

    if retrieved[0]["similarity"] < SIMILARITY_THRESHOLD:
        return FALLBACK

    context_blocks = []

    for item in retrieved:

        context_blocks.append(
            f"[SOURCE: {item['source']}]\n{item['text']}"
        )

    context = "\n\n".join(context_blocks)

    system_message = """
POLICY ASSISTANT

You are a Tata Play customer support policy assistant.

Answer the customer's question using ONLY the supplied policy context.

Do not invent information.
Do not use outside knowledge.
If the context does not contain the answer, reply exactly:

I don't have enough information to answer that.
"""

    user_message = f"""
CONTEXT:

{context}

QUESTION:

{question}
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

    return call_llm(messages).strip()


def main():

    print("TATA PLAY RAG POLICY ASSISTANT")
    print("==============================")

    # STEP 1: Build vector database.
    collection = build_vector_database()

    # STEP 2: Load evaluation questions.
    evaluation_df = pd.read_csv(EVAL_FILE)

    print("\nEvaluation questions:", len(evaluation_df))

    # STEP 3: Reset mock LLM.
    mock_llm.reset()

    results = []

    answerable_top1 = 0
    answerable_top3 = 0
    grounded_correct = 0
    ungrounded_fallback = 0

    answerable_similarities = []
    unanswerable_similarities = []

    for _, row in evaluation_df.iterrows():

        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        retrieved = retrieve(
            collection,
            question,
            k=TOP_K
        )

        top_sources = [
            item["source"] for item in retrieved
        ]

        top1_source = top_sources[0] if top_sources else None

        top1_similarity = (
            retrieved[0]["similarity"]
            if retrieved else 0
        )

        is_answerable = pd.notna(expected_file)

        top1_match = (
            is_answerable
            and top1_source == expected_file
        )

        top3_match = (
            is_answerable
            and expected_file in top_sources
        )

        if is_answerable:

            answerable_similarities.append(
                top1_similarity
            )

            if top1_match:
                answerable_top1 += 1

            if top3_match:
                answerable_top3 += 1

        else:

            unanswerable_similarities.append(
                top1_similarity
            )

        answer = answer_question(
            question,
            retrieved
        )

        if is_answerable:

            grounded = answer != FALLBACK

            if grounded:
                grounded_correct += 1

        else:

            grounded = answer != FALLBACK

            if not grounded:
                ungrounded_fallback += 1

        results.append({

            "question": question,

            "expected_file": (
                expected_file
                if is_answerable else None
            ),

            "expected_fact": (
                expected_fact
                if is_answerable else None
            ),

            "top1_source": top1_source,

            "top3_sources": " | ".join(top_sources),

            "top1_similarity": round(
                top1_similarity, 4
            ),

            "top1_match": bool(top1_match),

            "top3_match": bool(top3_match),

            "answer": answer,

            "grounded": grounded

        })

    # STEP 4: Save evaluation results.
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # STEP 5: Print evaluation summary.
    print("\nRETRIEVAL EVALUATION")
    print("--------------------")

    print("Answerable questions: 12")
    print("Unanswerable questions: 4")

    print(
        "Top-1 retrieval:",
        answerable_top1,
        "/ 12"
    )

    print(
        "Top-3 retrieval:",
        answerable_top3,
        "/ 12"
    )

    if answerable_similarities:

        print(
            "Answerable similarity minimum:",
            round(min(answerable_similarities), 4)
        )

        print(
            "Answerable similarity maximum:",
            round(max(answerable_similarities), 4)
        )

        print(
            "Answerable similarity mean:",
            round(
                sum(answerable_similarities)
                / len(answerable_similarities),
                4
            )
        )

    print("\nUNANSWERABLE QUESTION EVALUATION")
    print("--------------------------------")

    print(
        "Unanswerable similarities:",
        [
            round(value, 4)
            for value in unanswerable_similarities
        ]
    )

    print(
        "Correct fallback responses:",
        ungrounded_fallback,
        "/ 4"
    )

    print("\nANSWER GENERATION")
    print("-----------------")

    print(
        "Answerable questions answered:",
        grounded_correct,
        "/ 12"
    )

    print("\nSaved evaluation:", OUTPUT_FILE)


if __name__ == "__main__":
    main()