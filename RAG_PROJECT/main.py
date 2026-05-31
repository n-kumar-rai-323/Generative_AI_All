from dotenv import load_dotenv
from langchain_groq import ChatGroq
# from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
# url = "https://www.apple.com/macbook-pro/"
# data = WebBaseLoader(url)
# data = TextLoader(r"C:\Users\DevOps\Desktop\Generative AI\RAG_PROJECT\document_loaders\notes.txt")
# data = PyPDFLoader(r"C:\Users\DevOps\Desktop\Generative AI\RAG_PROJECT\document_loaders\git.pdf")
data = PyPDFLoader(r"C:\Users\DevOps\Desktop\Generative AI\RAG_PROJECT\document_loaders\git.pdf")

docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size =1000,
    chunk_overlap = 200
)

chunks = splitter.split_documents(docs)
templat = ChatPromptTemplate.from_messages(
    [
        ("system", "you are a AI that summarizes the text"),
        ("human", "{data}")
    ]
)

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

prompt = templat.format_messages(data =docs[0].page_content)

result = model.invoke(prompt)
print(result.content)