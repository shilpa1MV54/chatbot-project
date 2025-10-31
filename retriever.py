import os
import torch
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline
)


class RAG:
    def __init__(self):
        # === Paths ===
        db_path = "db"
        cache_dir = os.path.join(os.getcwd(), "hf_cache")
        os.makedirs(cache_dir, exist_ok=True)

        # === Model Names ===
        embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
        llm_model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

        # === Check for GPU ===
        print("\n🔍 Checking CUDA availability...")
        if torch.cuda.is_available():
            self.device = "cuda"
            print(f"✅ GPU found: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
        else:
            self.device = "cpu"
            print("⚠️ No GPU found — running on CPU (slower).")

        # === Load Embeddings (always on CPU) ===
        print(f"\n🔹 Loading embedding model: {embedding_model_name}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
            cache_folder=cache_dir
        )

        # === Load FAISS Database ===
        if not os.path.exists(db_path):
            raise FileNotFoundError("❌ FAISS database not found. Please run ingest.py first.")
        print("🔹 Loading FAISS vector database...")
        self.db = FAISS.load_local(db_path, self.embeddings, allow_dangerous_deserialization=True)

        # === BitsAndBytes config (for small GPUs) ===
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )

        # === Load LLM Model ===
        print(f"\n🔹 Loading model: {llm_model_name}")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                llm_model_name,
                quantization_config=bnb_config,
                device_map="auto",
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                torch_dtype=torch.float16,
            )
        except Exception as e:
            print(f"⚠️ Model load failed with error: {e}")
            print("⚠️ Falling back to CPU mode...")
            model = AutoModelForCausalLM.from_pretrained(
                llm_model_name,
                device_map={"": "cpu"},
                trust_remote_code=True,
                dtype=torch.float32,
            )

        # === Tokenizer ===
        tokenizer = AutoTokenizer.from_pretrained(llm_model_name, cache_dir=cache_dir)

        # === Create Generation Pipeline (no device argument; accelerate handles it) ===
        try:
            self.llm = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=500,
                do_sample=False,
                temperature=0.3,
                repetition_penalty=1.1,
                device_map=None
            )
        except ValueError:
            print("⚠️ Accelerate pipeline conflict detected, falling back to CPU pipeline.")
            self.llm = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                device="cpu",
                max_new_tokens=1000,
                do_sample=False,
                temperature=0.3,
                repetition_penalty=1.1
            )

        print("✅ Model and Embeddings loaded successfully!\n")

    # === Retrieve relevant documents ===
    def retrieve_relevant_docs(self, query, k=5, threshold=1.5):
        print(f"\n🔍 Searching for relevant documents...")
        results = self.db.similarity_search_with_score(query, k=k)

        print(f"Query: {query}")
        for i, (doc, score) in enumerate(results):
            print(f"   {i+1}. Score: {score:.3f} | Preview: {doc.page_content[:80]}...")

        # Filter by threshold
        filtered = [(doc, score) for doc, score in results if score < threshold]
        print(f"Filtered {len(filtered)} documents with threshold {threshold}")
        return filtered

    # === Generate Answer ===
    def answer(self, query):
        docs_with_scores = self.retrieve_relevant_docs(query, k=7)

        # 🚫 If no relevant documents
        if not docs_with_scores:
            print("🚫 Out-of-knowledge-base question detected.")
            return "Sorry, I couldn’t find this information in the knowledge base."

        # ✅ Check score threshold more strictly
        docs, scores = zip(*docs_with_scores)
        best_score = min(scores)
        print(f"✅ Best similarity score: {best_score:.3f}")

        if best_score > 1.3:  # smaller threshold = stricter
            print("⚠️ Weak match — skipping LLM generation.")
            return "Sorry, I couldn’t find this information in the knowledge base."

        # Build context from retrieved docs
        context = " ".join([d.page_content for d in docs])
        print(f"\nContext passed to LLM:\n{context}\n")

        # strict anti-hallucination prompt
        prompt = f"""
You are an expert in mining engineering.

Use ONLY the information given in the context below to answer the user's question clearly and completely.
If the context does not contain the answer, reply with:
"Sorry, I couldn’t find this information in the knowledge base."

---
Context:
{context}
---

Question: {query}

Write the answer in **clear, numbered points (1, 2, 3, ...)**.
Each point should start on a new line and be short, factual, and easy to understand.
If extra explanation is needed, add it under a section called **Explanation:** at the end.

Answer:
"""

        # Generate response
        output = self.llm(prompt)
        ans = output[0]['generated_text']

        # Clean the generated answer
        if "Answer:" in ans:
            ans = ans.split("Answer:")[-1].strip()
        elif "Question:" in ans:
            ans = ans.split("Question:")[-1].strip()

        # Fallback safety
        if "Sorry" not in ans and len(context.strip()) == 0:
            return "Sorry, I couldn’t find this information in the knowledge base."

        # Ensure each numbered point starts on a new line
        formatted_ans = ans.replace("1.", "\n1.").replace("2.", "\n2.").replace("3.", "\n3.").replace("4.", "\n4.").replace("5.", "\n5.")
        formatted_ans = formatted_ans.replace("Explanation:", "\n\nExplanation:\n")

        return formatted_ans.strip()





