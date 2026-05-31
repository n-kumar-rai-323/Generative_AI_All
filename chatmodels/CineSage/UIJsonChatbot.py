import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser
import json


# -----------------------------
# Streamlit UI Config
# -----------------------------
st.set_page_config(page_title="🎬 Movie Extractor", layout="centered")

st.title("🎬  AI - Movie Information Extractor")
st.write("Paste a movie paragraph and get structured JSON output instantly.")


# -----------------------------
# Pydantic Schema
# -----------------------------
class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


parser = PydanticOutputParser(pydantic_object=Movie)


# -----------------------------
# Model
# -----------------------------
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)


# -----------------------------
# Prompt
# -----------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Extract movie information from the paragraph.\n{format_instructions}"),
    ("human", "{paragraph}")
])

chain = prompt | model


# -----------------------------
# UI Input Box
# -----------------------------
user_input = st.text_area(
    "🎥 Enter Movie Paragraph",
    height=200,
    placeholder="Example: Directed by Christopher Nolan, The Dark Knight (2008)..."
)


# -----------------------------
# Button
# -----------------------------
if st.button("🚀 Extract Movie Info"):

    if user_input.strip() == "":
        st.warning("Please enter a movie paragraph first.")
    else:
        with st.spinner("Extracting movie data... 🎬"):

            response = chain.invoke({
                "paragraph": user_input,
                "format_instructions": parser.get_format_instructions()
            })

            movie = parser.parse(response.content)

            result_json = movie.model_dump()

        st.success("Extraction Complete!")

        # -----------------------------
        # Show JSON
        # -----------------------------
        st.subheader("📦 Structured JSON Output")
        st.json(result_json)

        # -----------------------------
        # Pretty UI View
        # -----------------------------
        st.subheader("🎬 Movie Details")

        st.write(f"**Title:** {movie.title}")
        st.write(f"**Release Year:** {movie.release_year}")
        st.write(f"**Director:** {movie.director}")
        st.write(f"**Rating:** {movie.rating}")

        st.write("**Genre:**")
        st.write(", ".join(movie.genre) if movie.genre else "N/A")

        st.write("**Cast:**")
        st.write(", ".join(movie.cast) if movie.cast else "N/A")

        st.write("**Summary:**")
        st.info(movie.summary)