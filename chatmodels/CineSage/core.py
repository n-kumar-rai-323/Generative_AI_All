from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Model
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# Chat Prompt (Correct way)
prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are an expert information extraction assistant.

Extract useful information from the text below.

Rules:
- Extract only what is mentioned or strongly implied
- Do NOT hallucinate missing data
- If something is not mentioned, write "Not mentioned"
- Keep output clean and structured
- Also write a short 1–2 line summary at the end

Extract in this format:

Movie Name:
Year:
Genre:
Director:
Main Characters:
Cast:
Themes / Message:
Setting:
Language:
Country:

Short Summary:
"""),

    ("human", "Extract information from this paragraph:\n\n{paragraph}")
])

# Chain
chain = prompt | model

# Input
input_text = input("Give your paragraph: ")

# Run
response = chain.invoke({"paragraph": input_text})

print(response.content)