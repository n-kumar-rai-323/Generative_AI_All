from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel


model = ChatMistralAI(model="mistral-small")
parser = StrOutputParser()

short_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 1-2 lines "
)

detailed_prompt= ChatPromptTemplate.from_template(
    "Ëxplain  {topic} in detail"
)

topic = "Machine Learning "

chain =RunnableParallel({
    "short": short_prompt | model | parser,
    "detailed": detailed_prompt | model | parser
})

result = chain.invoke({"topic" :"Who is Primister in Nepal Now"})
print(result['short'])
print(result['detailed'])
