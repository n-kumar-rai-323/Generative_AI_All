import time
from langchain_mistralai import ChatMistralAI
from httpx import HTTPStatusError
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
messages =[
    SystemMessage(content="you are a funny AI agent ")
]

model = ChatMistralAI(
    model="mistral-medium-latest",
    temperature=0
)

while True:
    prompt = input("You: ")
    
    messages.append(HumanMessage(content=prompt))
    if prompt == "0":
        break

    try:
        response = model.invoke(prompt)
        messages.append(AIMessage.content(content = response.content))
        print("Bot:", response.content)

    except HTTPStatusError:
        print("Bot: Server busy 😅 Retrying in 3 seconds...")
        time.sleep(3)
print(messages)