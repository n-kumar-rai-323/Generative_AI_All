from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv
load_dotenv()


from langchain_core.documents import Document

docs = [
    Document(
        page_content="Artificial Intelligence is the simulation of human intelligence by machines.",
        metadata={"source": "AI_book"}
    ),

    Document(
        page_content="Data Science involves data analysis, visualization, statistics, and machine learning.",
        metadata={"source": "DataScience_book"}
    ),

    Document(
        page_content="Deep Learning is a subset of machine learning that uses neural networks with many layers.",
        metadata={"source": "DL_book"}
    )
]

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents= docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)



result = vectorstore.similarity_search("What is used for data analysis ?")
for i in result:
    print(i)