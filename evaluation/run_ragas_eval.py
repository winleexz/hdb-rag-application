import sys
import types
import os
import json
import asyncio
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from functools import partial
from datasets import Dataset

# RAGAS VERTEXAI Import
dummy_vertex = types.ModuleType("langchain_community.chat_models.vertexai")
dummy_vertex.ChatVertexAI = type("ChatVertexAI", (object,), {})
sys.modules["langchain_community.chat_models.vertexai"] = dummy_vertex

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace, HuggingFaceEmbeddings

load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

BASE_DIR = Path(__file__).resolve().parent.parent
RESPONSES_CSV_PATH = BASE_DIR / "evaluation" / "rag_ragas_responses.csv"
SUMMARY_CSV_PATH = BASE_DIR / "evaluation" / "ragas_evaluation_results.csv"
DETAILED_CSV_PATH = BASE_DIR / "evaluation" / "ragas_detailed_results.csv"

df_responses = pd.read_csv(RESPONSES_CSV_PATH)

judge_endpoint = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    task="text-generation",
    max_new_tokens=5120,
    temperature=0.01,
    timeout=300,
    huggingfacehub_api_token=HF_TOKEN,
)

# Instantiate base Chat LLM & Wrapper
chat_llm = ChatHuggingFace(llm=judge_endpoint)
judge_llm = LangchainLLMWrapper(chat_llm)

# Robust Async Patch to catch capacity/parsing exceptions gracefully
async def safe_agenerate_text(prompt, *args, **kwargs):
    loop = asyncio.get_running_loop()
    
    def sync_call():
        try:
            return judge_llm.generate_text(prompt, **kwargs)
        except (StopIteration, Exception) as e:
            # Prevent unhandled generator or capacity errors from crashing the asyncio loop
            raise RuntimeError(f"Endpoint inference error: {e}") from e

    return await loop.run_in_executor(None, sync_call)

judge_llm.agenerate_text = safe_agenerate_text

# ---------------------------------------------------------------------

# Embedding 1: BGE-Large
bge_embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
bge_eval_embeddings = LangchainEmbeddingsWrapper(bge_embeddings)

# Embedding 2: Granite
granite_embeddings = HuggingFaceEmbeddings(
    model_name="ibm-granite/granite-embedding-english-r2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
granite_eval_embeddings = LangchainEmbeddingsWrapper(granite_embeddings)

# Track completed permutations for resume capability
completed_permutations = set()
if DETAILED_CSV_PATH.exists():
    try:
        det_df = pd.read_csv(DETAILED_CSV_PATH)
        if "model_permutation" in det_df.columns:
            completed_permutations = set(det_df["model_permutation"].dropna().unique())
            print(f"Detected existing detailed results.")
    except Exception:
        pass

for combo_name, group in df_responses.groupby("permutation"):
    if combo_name in completed_permutations:
        print(f"\nSkipping [{combo_name}] (Already evaluated and saved).")
        continue

    # Select embedding wrapper according to retriever used
    if "BGE" in combo_name:
        current_eval_embeddings = bge_eval_embeddings
        print(f"\nUsing BGE embeddings for [{combo_name}]")
    elif "Granite" in combo_name:
        current_eval_embeddings = granite_eval_embeddings
        print(f"\nUsing Granite embeddings for [{combo_name}]")
    else:
        current_eval_embeddings = bge_eval_embeddings

    print(f"==========================================")
    print(f" EVALUATING PERMUTATION: [{combo_name}]")
    print(f"==========================================\n")

    # Build evaluation dataset using Hugging Face Dataset format
    questions = group["user_input"].tolist()
    answers = group["response"].tolist()
    contexts = [
        json.loads(row["retrieved_contexts"]) if isinstance(row["retrieved_contexts"], str) else row["retrieved_contexts"]
        for _, row in group.iterrows()
    ]
    references = group["reference"].tolist() if "reference" in group.columns else None

    data_dict = {
        "question": questions,
        "answer": answers,
        "contexts": contexts
    }
    if references:
        data_dict["ground_truth"] = references

    ragas_dataset = Dataset.from_dict(data_dict)

    # Execute Ragas evaluation with throttled concurrency via RunConfig
    eval_result = evaluate(
        dataset=ragas_dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=judge_llm,
        embeddings=current_eval_embeddings,
        run_config=RunConfig(
            max_workers=1,      # Process sequentially to avoid HF capacity errors
            max_retries=5,      # Retry transient parser / endpoint network errors
            timeout=300,
            max_wait=180
        )
    )

    df_res = eval_result.to_pandas()
    df_res["model_permutation"] = combo_name

    # Save detailed results for each permutation
    detailed_exists = DETAILED_CSV_PATH.exists()
    df_res.to_csv(
        DETAILED_CSV_PATH,
        mode="a" if detailed_exists else "w",
        header=not detailed_exists,
        index=False
    )
    print(f"Saved detailed query metrics for [{combo_name}] -> {DETAILED_CSV_PATH.name}")

    # Save summary metrics for each permutation
    summary_row = pd.DataFrame([{
        "Permutation": combo_name,
        "Faithfulness": df_res.get("faithfulness", pd.Series([0.0])).mean(),
        "Answer Relevancy": df_res.get("answer_relevancy", pd.Series([0.0])).mean()
    }])

    summary_exists = SUMMARY_CSV_PATH.exists()
    summary_row.to_csv(
        SUMMARY_CSV_PATH,
        mode="a" if summary_exists else "w",
        header=not summary_exists,
        index=False
    )
    print(f"Saved summary metrics for [{combo_name}] -> {SUMMARY_CSV_PATH.name}")

    # Add to in-memory set so resume works during the same execution
    completed_permutations.add(combo_name)

print(f"\nEvaluation Complete! Detailed results saved incrementally in:\n - {DETAILED_CSV_PATH}")