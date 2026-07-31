from langgraph.graph import StateGraph, START, END, add_messages
from langchain_core.messages import BaseMessage
from langgraph.graph.state import CompiledStateGraph
from typing import Annotated, Literal, TypedDict
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.exceptions import OutputParserException
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel, Field, ValidationError

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    plan: list[str]

class Plan(BaseModel):
    steps: list[str] = Field(min_length=1, description="Ordered steps needed to answer the user")

def create_agent(model_name: str, agent_with_tools: CompiledStateGraph, checkpointer: BaseCheckpointSaver = None):
    model = ChatOllama(model=model_name, temperature=0)
    planner = model.with_structured_output(Plan, method="json_schema")

    def plan_node(state: State):
        try:
            result = planner.invoke([
                SystemMessage(content="Create a concise, ordered plan for answering the user."),
                *state['messages'],
            ])
            plan = Plan.model_validate(result)
        except (OutputParserException, ValidationError, TypeError, ValueError):
            plan = Plan(steps=["Respond fully to the user's request."])
        return {'plan': plan.steps}

    def execute_node(state: State):
        plan = state['plan']
        task = plan[0]
        result = agent_with_tools.invoke({
            'messages': [*state['messages'], HumanMessage(content=f'Task: {task}')]
        })
        return {'messages': [result['messages'][-1]], 'plan': plan[1:]}

    def summarize_node(state: State):
        result = model.invoke([
            SystemMessage(content="Answer the user's request using the completed work below. Be concise and direct."),
            *state['messages'],
        ])
        return {'messages': [AIMessage(content=result.content)]}

    def should_continue(state: State) -> Literal['execute', 'summarize']:
        if state['plan']:
            return 'execute'
        return 'summarize'

    workflow = StateGraph(State)

    workflow.add_node("plan", plan_node)
    workflow.add_node('execute', execute_node)
    workflow.add_node('summarize', summarize_node)

    workflow.add_edge(START, "plan")
    workflow.add_edge("plan", "execute")
    workflow.add_conditional_edges('execute', should_continue, {
        'execute':'execute',
        'summarize':'summarize'
    })
    workflow.add_edge("summarize", END)
    reflection_agent = workflow.compile(checkpointer=checkpointer)

    return reflection_agent

