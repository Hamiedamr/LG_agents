from langchain_ollama import ChatOllama
from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def create_agent( 
                 model_name: str, 
                 tools: list = [],
                 checkpointer: BaseCheckpointSaver | None = None
                 ):
    model = ChatOllama(model=model_name).bind_tools(tools) if tools else ChatOllama(model=model_name)

    def call_model(state: State):
        response = model.invoke(state['messages'])
        return {'messages': [response]}

    workflow = StateGraph(State)
    workflow.add_node("model", call_model)
    workflow.add_node("tools", ToolNode(tools))

    workflow.add_edge(START, "model")
    workflow.add_conditional_edges("model", tools_condition)
    workflow.add_edge("tools", "model")

    return workflow.compile(checkpointer=checkpointer)

