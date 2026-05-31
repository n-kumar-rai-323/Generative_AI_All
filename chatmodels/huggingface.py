from dotenv import load_dotenv
load_dotenv()


from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    temperature=0.7,
   
)

model = ChatHuggingFace(llm=llm)

response = model.invoke("Who are you?")
print(response.content)