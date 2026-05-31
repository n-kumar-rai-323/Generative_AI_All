import os
from langchain_community.document_loaders import TextLoader

# file_path = os.path.join(os.path.dirname(__file__), "notes.txt")
data = TextLoader(r"C:\Users\DevOps\Desktop\Generative AI\RAG_PROJECT\document_loaders\notes.txt")

docs = data.load()

print(docs[0])