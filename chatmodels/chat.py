from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq

model = ChatGroq(
    model="llama-3.1-8b-instant"
)

response = model.invoke("What is machine learning")
print(response.content)