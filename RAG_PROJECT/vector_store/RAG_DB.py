from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# =========================
# LOAD PDF
# =========================

loader = PyPDFLoader(
    r"C:\Users\DevOps\Desktop\Generative AI\RAG_PROJECT\document_loaders\git.pdf"
)

docs = loader.load()

print(f"Total Pages: {len(docs)}")


# =========================
# SPLIT DOCUMENTS
# =========================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

split_docs = splitter.split_documents(docs)

print(f"Total Chunks: {len(split_docs)}")


# =========================
# CREATE EMBEDDING MODEL
# =========================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# =========================
# STORE INTO CHROMA DB
# =========================

vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

print("✅ Embeddings Created Successfully!")