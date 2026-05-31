from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader(r"C:\Users\DevOps\Desktop\Generative AI\RAG_PROJECT\document_loaders\git.pdf")

docs = data.load()

print(docs)