from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
import asyncio
from langchain_core.messages import BaseMessage
from typing import Annotated
from langgraph.graph import MessagesState
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
import gradio as gr

llm = ChatOpenAI(
    model="qwen2.5",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
    api_key="null",  # if you prefer to pass api key in directly instaed of using env vars
    base_url="http://127.0.0.1:8080/v1",
)
SYSTEM_INSTRUCTION = """You are a tool-using assistant. 
- If the user asks for date/time or days-until, you MUST call the appropriate tool instead of answering from memory. 
- If a tool is available that answers the user’s request, ALWAYS call it and then summarize the tool output for the user.
- Never fabricate results; prefer tool calls."""

async def main():
    client =  MultiServerMCPClient({
        "strings": {
            "command": "python3",
            "args": ["string_tools_server.py"],  # Update path
            "transport": "stdio",
        },
        "datetime": {
            "command": "python3",
            "args": ["datetime_tools_server.py"],  # Update path
            "transport": "stdio",
        }
    })
    tools = await client.get_tools()
    print(tools)
    print("Loaded tools:")
    for t in tools:
        try:
            print(" -", t.name)
        except Exception:
            print(" -", t)

    agent = create_react_agent(llm, tools = tools, prompt = SYSTEM_INSTRUCTION)

    class State(TypedDict):
        # Messages have the type "list". The `add_messages` function
        # in the annotation defines how this state key should be updated
        # (in this case, it appends messages to the list, rather than overwriting them)
        messages: Annotated[list, add_messages]


    async def talk(state: State):
        # Let the prebuilt ReAct agent handle tool-calls internally (async path)
        response = await agent.ainvoke({"messages": state["messages"]})
        for m in response['messages']:
                m.pretty_print()
        return {"messages": response["messages"]}
    
    graph_builder = StateGraph(State)

    graph_builder.add_node("talk", talk)
    graph_builder.add_edge(START,"talk")
    graph_builder.add_edge("talk",END)


    async def echo(message, history):
        # Convert Gradio history (list of dicts) to LangChain message tuples
        msgs = []
        for h in history or []:
            role = h.get("role")
            content = h.get("content", "")
            if role == "user":
                msgs.append(("user", content))
            else:
                msgs.append(("assistant", content))
        # Append the latest user message
        msgs.append(("user", message))

        # Compile the graph once per call (simple demo). For production, compile once outside.
        async with AsyncSqliteSaver.from_conn_string(":memory:") as memory:
            graph = graph_builder.compile(checkpointer=memory)
            config = {"configurable": {"thread_id": "thread-21"}}
            # Use async invoke so internal tool calls are awaited
            s = await graph.ainvoke({"messages": msgs}, config)

        # Return the assistant text only; Gradio ChatInterface (type="messages") accepts a string here
        last = s["messages"][-1]
        try:
            return last.content
        except AttributeError:
            return str(last)
    
    demo = gr.ChatInterface(
        fn=echo,  # The function that handles the chatbot's response
        type="messages",  # Specifies that the interface is for a chat
        examples=["hello", "how are you?", "tell me a joke"], # Example user inputs
        title="Echo Bot" # Title for the chatbot interface
    )

    demo.launch()

if __name__ == "__main__":
    asyncio.run(main())