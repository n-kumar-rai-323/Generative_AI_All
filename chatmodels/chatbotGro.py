from dotenv import load_dotenv
load_dotenv()

import time
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# ✅ Model
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# ✅ Memory (chat history)
messages = [
    SystemMessage(content="You are a funny AI agent")
]

print("Chatbot started (type 0 to exit)\n")

while True:
    prompt = input("You: ")

    if prompt == "0":
        break

    # add user message
    messages.append(HumanMessage(content=prompt))

    try:
        # IMPORTANT: pass FULL history
        response = model.invoke(messages)

        bot_reply = response.content
        print("Bot:", bot_reply)

        # store AI response
        messages.append(AIMessage(content=bot_reply))

    except Exception as e:
        print("Bot: Error occurred 😅", str(e))
        time.sleep(2)

print("\nFinal conversation history:")
for msg in messages:
    print(msg)