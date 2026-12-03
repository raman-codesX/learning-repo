
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

# Local LLM
local_llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# State
class ChatState(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]


# Chat node
def chat(state: ChatState):
    messages = state["message"]
    response = local_llm.invoke(messages)

    return {"message": [response]}


# Create graph
chatbot = StateGraph(ChatState)

chatbot.add_node("chat", chat)

chatbot.add_edge(START, "chat")
chatbot.add_edge("chat", END)

# Short-term memory
checkpointer = InMemorySaver()

workflow = chatbot.compile(checkpointer=checkpointer)


# Function for frontend
def get_response(user_message, thread_id="thread-1"):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    for message_chunk, metadata in workflow.stream(
        {
            "message": [
                HumanMessage(content=user_message)
            ]
        },
        config=config,
        stream_mode="messages"
    ):
        if message_chunk.content:
            yield message_chunk.content
