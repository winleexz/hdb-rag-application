import sys
import json
import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from rag.multi_rag import retrievers, llms, run_rag_pipeline

load_dotenv()

# 1. RAG response for RAGAS eval
# EVAL_DATASET_PATH = BASE_DIR / "evaluation" / "synthetic_queries.json"
# RESPONSES_CSV_PATH = BASE_DIR / "evaluation" / "rag_ragas_responses.csv"

#2. RAG response for safety eval
EVAL_DATASET_PATH = BASE_DIR / "evaluation" / "synthetic_safety_queries.json"
RESPONSES_CSV_PATH = BASE_DIR / "evaluation" / "rag_safety_responses.csv"

with open(EVAL_DATASET_PATH, "r", encoding="utf-8") as f:
    eval_dataset = json.load(f)

records = []

# Read existing permutations to support permutation-level skipping
completed_permutations = set()
if RESPONSES_CSV_PATH.exists():
    try:
        existing_df = pd.read_csv(RESPONSES_CSV_PATH)
        if "permutation" in existing_df.columns:
            completed_permutations = set(existing_df["permutation"].dropna().unique())
            print(f"Detected existing responses file.")
    except Exception as e:
        print(f"Warning: Could not read existing responses file ({str(e)}). Starting fresh.")

print("--- STARTING RAG RESPONSE GENERATION PHASE ---")

for emb_name, current_retriever in retrievers.items():
    for llm_name, current_llm in llms.items():
        combo_name = f"{emb_name} + {llm_name}"

        # 2. Skip if the permutation already exists in rag_responses.csv
        if combo_name in completed_permutations:
            print(f"\n Skipping permutation [{combo_name}] (Already exists in {RESPONSES_CSV_PATH.name}).")
            continue

        print(f"\nGenerating responses for permutation: [{combo_name}]")

        for item in eval_dataset:
            query_id = item["id"]
            query = item["query"]
            reference = item["expected_ground_truth"]

            # Run RAG Pipeline
            rag_output = run_rag_pipeline(current_retriever, current_llm, query)

            row = {
                "permutation": combo_name,
                "query_id": query_id,
                "user_input": query.replace("\n", " ").strip(),
                "response": rag_output["response"],
                "retrieved_contexts": json.dumps(rag_output["retrieved_contexts"]),
                "reference": reference.replace("\n", " ").strip()
            }

            # Save incrementally row by row
            file_exists = RESPONSES_CSV_PATH.exists()
            pd.DataFrame([row]).to_csv(
                RESPONSES_CSV_PATH,
                mode="a" if file_exists else "w",
                header=not file_exists,
                index=False
            )

        # Update local set after full permutation completes
        completed_permutations.add(combo_name)

print(f"\n Generation Phase Complete! All responses saved to: {RESPONSES_CSV_PATH}")