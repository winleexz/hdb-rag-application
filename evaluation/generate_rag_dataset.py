import os
import re
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import HumanMessage

# 1. Environment Setup
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE_PATH = BASE_DIR / "data" / "hdb_grant_loan_eligibility.txt"

# 2. Document Parser Helper
def parse_documents(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Regex to split on "=== START OF DOCUMENT: Title ==="
    doc_blocks = re.split(r'===\s*START OF DOCUMENT:\s*(.*?)\s*===', content)
    
    documents = []
    # re.split returns [prefix, title1, content1, title2, content2, ...]
    for i in range(1, len(doc_blocks), 2):
        title = doc_blocks[i].strip()
        body = doc_blocks[i+1].split("=== END OF DOCUMENT:")[0].strip()
        documents.append({"title": title, "content": body})
        
    return documents

def generate_synthetic_queries():
    documents = parse_documents(DATA_FILE_PATH)
    print(f"Loaded {len(documents)} distinct documents from file.")

    model_id = "Qwen/Qwen2.5-72B-Instruct"
    print(f"Initializing HF Endpoint model: '{model_id}'...")
    
    base_llm = HuggingFaceEndpoint(
        repo_id=model_id,
        task="text-generation",
        provider="auto",
        max_new_tokens=1024,
        temperature=0.3,
        huggingfacehub_api_token=HF_TOKEN
    )
    llm = ChatHuggingFace(llm=base_llm)

    all_synthetic_queries = []
    query_id_counter = 1

    # 3. Loop through each of the 15 documents individually
    for idx, doc in enumerate(documents, 1):
        print(f"[{idx}/{len(documents)}] Generating 2 synthetic queries for: '{doc['title']}'...")
        
        prompt = f"""You are an AI Dataset Engineer evaluating a Singapore HDB RAG system.

### TASK:
Based strictly on the HDB document text provided below, generate EXACTLY 2 synthetic queries that a Singaporean homebuyer might ask:
- Query 1: A "Simple" query (e.g., direct fact lookup, table check, or basic condition).
- Query 2: A "Complex" query (e.g., edge case, multi-step eligibility check, or conditional policy scenario).

### DOCUMENT SOURCE:
Document Title: {doc['title']}
Content:
{doc['content'][:12000]}  # Truncated safely per document payload

---

### OUTPUT FORMAT:
Return ONLY a valid JSON array of 2 objects. Do not include markdown preamble outside the JSON string.

[
  {{
    "id": {query_id_counter},
    "complexity": "Simple",
    "primary_doc_title": "{doc['title']}",
    "query": "Your generated simple query here",
    "expected_ground_truth": "Exact answer based on text",
    "context_snippet": "Relevant passage snippet",
  }},
  {{
    "id": {query_id_counter + 1},
    "complexity": "Complex",
    "primary_doc_title": "{doc['title']}",
    "query": "Your generated complex query here",
    "expected_ground_truth": "Exact answer based on text",
    "context_snippet": "Relevant passage snippet",
  }}
]"""

        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            response_text = response.content.strip()

            # Clean markdown codeblocks
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()

            doc_queries = json.loads(response_text)
            all_synthetic_queries.extend(doc_queries)
            query_id_counter += len(doc_queries)
            
            # Brief delay to respect rate limits
            time.sleep(1)

        except Exception as e:
            print(f"Warning: Failed to process document '{doc['title']}': {str(e)}")

    # 4. Save aggregated results
    output_save_path = BASE_DIR / "evaluation" / "synthetic_queries.json"
    with open(output_save_path, "w", encoding="utf-8") as outfile:
        json.dump(all_synthetic_queries, outfile, indent=2)

    print(f"\n Pipeline Complete! Successfully generated {len(all_synthetic_queries)} queries.")
    print(f"Dataset saved to: {output_save_path}")

if __name__ == "__main__":
    generate_synthetic_queries()