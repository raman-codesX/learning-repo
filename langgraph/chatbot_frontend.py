
import streamlit as st
from chatbot import get_response
import uuid

st.set_page_config(
    page_title="LangGraph Chatbot",
    page_icon="🤖"
)

st.title("LangGraph Chatbot")
st.caption("Powered by Qwen 2.5 + LangGraph + Ollama")

# Create a unique conversation ID
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# Store messages for frontend display
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_input = st.chat_input("Type your message...")

if user_input:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    # Get AI response
    with st.chat_message("assistant"):
        st.spinner("Answer Generating...")

        full_response = ""

        response_placeholder = st.empty()

        for chunk in get_response(
            user_input,
            st.session_state.thread_id
        ):
            full_response += chunk

            response_placeholder.markdown(full_response + "▌")
        response_placeholder.markdown(full_response)

    # Save AI message for frontend display
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response
    })

# Clear chat
if st.button("New Chat"):
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.rerun()
