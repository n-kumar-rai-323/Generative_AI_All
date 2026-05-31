import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Model
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# Prompt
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


# ---------------- UI ----------------
st.title("🎬 Movie Info Extractor")

st.write("Enter a movie description paragraph below:")

# Input box
user_input = st.text_area("Paragraph")

# Button
if st.button("Extract Information"):
    if user_input.strip() == "":
        st.warning("Please enter a paragraph first.")
    else:
        with st.spinner("Extracting information..."):
            response = chain.invoke({"paragraph": user_input})
            st.subheader("Extracted Information")
            st.write(response.content)