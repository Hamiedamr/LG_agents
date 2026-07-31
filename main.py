import sqlite3
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import AIMessageChunk
from agent_with_tools import create_agent as create_agent_with_tools
from reflection_agent import create_agent as create_reflection_agent
from utils import draw_graph

MODEL_NAME = "gemma4:31b-cloud"

def main():
    thread_id = str(uuid4())
    with sqlite3.connect("reflection_agent.db", check_same_thread=False) as connection:
        checkpointer = SqliteSaver(connection)
        react_agent = create_agent_with_tools(
            model_name=MODEL_NAME,
            tools=[],
        )
        reflection_agent = create_reflection_agent(
            model_name=MODEL_NAME,
            agent_with_tools=react_agent,
            checkpointer=checkpointer,
        )
        # draw_graph(reflection_agent, "reflection.png")

        while True:
            try:
                user_input = input(">> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            if user_input.lower() in {"exit", "quit"}:
                print("Bye!")
                break
            if not user_input:
                continue

            stream_response = reflection_agent.stream(
                {'messages': [{'role': 'user', 'content': user_input}]},
                config={'configurable': {'thread_id': thread_id}},
                stream_mode=['updates'],
                version='v2'
            )
            for chunk in stream_response:
                for node_name, state in chunk['data'].items():
                    if node_name == 'summarize':
                        for message in state['messages']:
                            message.pretty_print()
if __name__ == '__main__':
    main()