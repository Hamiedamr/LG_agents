# LangGraph Reflection Agent

A command-line LangGraph agent that plans a request, executes each plan step with a tool-enabled agent, and produces a final response. Conversation checkpoints are stored in `reflection_agent.db`.

## Setup

Install dependencies and make sure the configured Ollama model is available:

```powershell
uv sync
ollama pull gemma4:31b-cloud
```

## Run

```powershell
uv run python main.py
```

Enter `exit` or `quit` to stop the application. The compiled graph is written to `reflection.png` at startup.