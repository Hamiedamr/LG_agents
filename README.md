# LangGraph Reflection Agent

A command-line LangGraph agent that plans a request, executes each plan step with a tool-enabled agent, and produces a final response. Conversation checkpoints are stored in `reflection_agent.db`.

## Setup

Install dependencies and make sure the configured Ollama model is available:

```powershell
uv sync
ollama pull gemma4:31b-cloud
```

User information exposed by the `get_user_info` tool is read from these optional environment variables:

- `AGENT_USER_NAME`
- `AGENT_USER_AGE`
- `AGENT_USER_PROFESSION`
- `AGENT_USER_COMPANY`
- `AGENT_USER_EDUCATION`

Unset values are returned as `Not configured`.

## Run

```powershell
uv run python main.py
```

Enter `exit` or `quit` to stop the application. The compiled graph is written to `reflection.png` at startup.