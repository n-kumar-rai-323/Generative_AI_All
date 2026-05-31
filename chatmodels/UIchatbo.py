import streamlit as st
from dotenv import load_dotenv
import time

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# =========================
# Model (same as yours)
# =========================
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# =========================
# Session State (memory)
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content="You are a funny AI agent")
    ]

# =========================
# UI Title
# =========================
st.title("💬 AI Chatbot")

st.write("Chatbot started (type message below)")

# =========================
# Display chat history
# =========================
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)

    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)

# =========================
# Input box
# =========================
prompt = st.chat_input("Type your message...")

if prompt:
    if prompt == "0":
        st.stop()

    # show user message
    with st.chat_message("user"):
        st.write(prompt)

    # store user message
    st.session_state.messages.append(HumanMessage(content=prompt))

    try:
        # get response (FULL history passed exactly like your CLI version)
        response = model.invoke(st.session_state.messages)

        bot_reply = response.content

        # show bot response
        with st.chat_message("assistant"):
            st.write(bot_reply)

        # store bot response
        st.session_state.messages.append(AIMessage(content=bot_reply))

    except Exception as e:
        with st.chat_message("assistant"):
            st.write("Error occurred 😅", str(e))
        time.sleep(2)