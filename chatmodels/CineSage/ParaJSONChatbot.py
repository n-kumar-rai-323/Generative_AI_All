from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser
import json


# -----------------------------
# 1. Pydantic Schema
# -----------------------------
class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


# -----------------------------
# 2. Parser
# -----------------------------
parser = PydanticOutputParser(pydantic_object=Movie)


# -----------------------------
# 3. Model (Groq)
# -----------------------------
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)


# -----------------------------
# 4. Prompt Template
# -----------------------------
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an expert movie information extraction assistant.

Extract structured movie data from the given paragraph.

{format_instructions}
        """
    ),
    ("human", "{paragraph}")
])


# -----------------------------
# 5. Chain
# -----------------------------
chain = prompt | model


# -----------------------------
# 6. Input
# -----------------------------
input_text = input("Give your paragraph: ")


# -----------------------------
# 7. Run LLM
# -----------------------------
response = chain.invoke({
    "paragraph": input_text,
    "format_instructions": parser.get_format_instructions()
})


# -----------------------------
# 8. Parse to Pydantic Object
# -----------------------------
movie = parser.parse(response.content)


# -----------------------------
# 9. OUTPUT AS JSON (IMPORTANT)
# -----------------------------
print("\n🎬 Structured Movie JSON Output:\n")

print(json.dumps(movie.model_dump(), indent=2))