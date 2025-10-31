import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# === Paths ===
DATA_FOLDER = "data"
DB_FAISS_PATH = "db"

# === Ensure data folder exists ===
if not os.path.exists(DATA_FOLDER):
    os.makedirs(DATA_FOLDER)
    print(f"📁 Created empty folder '{DATA_FOLDER}'. Please add .pdf, .docx, or .txt files inside it.")
    exit()

# === Initialize embeddings ===
embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
print(f"🔹 Loading embedding model: {embedding_model_name}")
embeddings = HuggingFaceEmbeddings(
    model_name=embedding_model_name,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# === Load documents ===
docs = []
print(f"\n📂 Reading files from: {DATA_FOLDER}")
for file in os.listdir(DATA_FOLDER):
    if file.startswith("."):
        continue  # skip hidden files
    path = os.path.join(DATA_FOLDER, file)
    if file.endswith(".pdf"):
        loader = PyPDFLoader(path)
    elif file.endswith(".docx"):
        loader = Docx2txtLoader(path)
    elif file.endswith(".txt"):
        loader = TextLoader(path)
    else:
        print(f"⚠️ Skipping unsupported file: {file}")
        continue

    file_docs = loader.load()
    docs.extend(file_docs)
    print(f"✅ Loaded {len(file_docs)} documents from '{file}'")

if not docs:
    print("❌ No valid documents found in 'data' folder. Add files and re-run.")
    exit()

# === Split text into smaller chunks ===
print("\n🔹 Splitting documents into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=100)
split_docs = splitter.split_documents(docs)

print(f"✅ Created {len(split_docs)} chunks for vector embedding.")

# === Create FAISS Vector Store ===
print("\n🔹 Creating FAISS vector database...")
db = FAISS.from_documents(split_docs, embeddings)

# === Save Database ===
db.save_local(DB_FAISS_PATH)
print(f"✅ FAISS database saved successfully at: '{DB_FAISS_PATH}'")


