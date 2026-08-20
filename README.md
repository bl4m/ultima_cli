# UltimaCLI 🚀
> **Production-Grade Autonomous CLI AI Agent in Python**

UltimaCLI (`ultima_cli`) is a developer showcase project demonstrating Retrieval-Augmented Generation (RAG), tool calling, dynamic model switching, interactive REPL workflows, and autonomous system execution following the ReAct (Reasoning + Acting) paradigm.

---

## 🌟 Key Features

1. **Autonomous ReAct Agent Loop**:
   - Iterative reasoning engine (**Thought -> Action -> Observation -> Final Answer**).
   - Generates code, inspects files, runs terminal verification commands, detects failures, and auto-corrects code until tasks succeed.

2. **Interactive REPL & Slash Commands**:
   - Continuous shell with auto-completion and command history persistence (`~/.ultima_history`).
   - Slash commands: `/help`, `/model`, `/rag ingest`, `/rag search`, `/usage`, `/clear`, `/history`.

3. **Dynamic LLM Multi-Model Switching**:
   - Powered by LiteLLM to seamlessly switch models on the fly (`gpt-4o`, `gpt-4o-mini`, `claude-3-7-sonnet`, `claude-3-5-sonnet`, `ollama/llama3`, etc.).

4. **Local Vector Store RAG Engine**:
   - Embeds and indexes codebases (`.py`, `.md`, `.json`, `.txt`) into a persistent local **ChromaDB** vector database.
   - Autonomous RAG retrieval tool (`rag_search`) allows the agent to pull relevant project context when needed.

5. **Rich System Safety & Toolchain**:
   - Executable tools for file I/O (`read_file`, `write_file`), file tree discovery (`list_directory`), and Bash command execution (`execute_bash`).
   - Interactive prompt guard for destructive terminal commands (`rm -rf`, `sudo`, `dd`, `chmod -R`).

---

## 🏗️ Architecture Layout

```
ultima_cli/
├── ultima/
│   ├── __init__.py        # Package metadata
│   ├── main.py            # Typer entrypoint & interactive REPL launcher
│   ├── config.py          # Settings, environment variables & token usage stats
│   ├── agent.py           # ReAct autonomous loop engine & LiteLLM completion
│   ├── rag.py             # ChromaDB vector store engine & semantic text chunker
│   ├── tools.py           # Tool registry (File I/O, Bash execution, RAG search)
│   └── ui.py              # Rich UI formatting, markdown panels, tables & spinners
├── tests/
│   ├── __init__.py
│   └── test_agent.py      # Pytest suite covering agent, tools, RAG & CLI
├── requirements.txt       # Project dependencies
├── setup.py               # Package setup script
└── README.md              # Documentation & showcase guide
```

---

## ⚡ Quickstart Guide

### 1. Installation & Environment Setup

```bash
# Clone or navigate to the project directory
cd ultima_cli

# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies in editable mode
pip install -e .
```

### 2. Configure API Keys

Create a `.env` file or export your LLM provider keys:

```bash
export OPENAI_API_KEY="sk-proj-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GEMINI_API_KEY="AIzaSy..."
export GROQ_API_KEY="gsk_..."

# Optional default model override:
export LLM_MODEL="gemini/gemini-2.0-flash"  # or groq/llama-3.3-70b-versatile, gpt-4o, etc.
```

---

## 🎮 Usage Modes

### Mode A: Interactive REPL Session

Launch the continuous prompt_toolkit shell:

```bash
ultima repl
```

Or simply run `ultima` without arguments:

```bash
ultima
```

#### Available Slash Commands inside REPL:
- `/help` - Render stylized Markdown table of slash commands and agent tools.
- `/model <model_name>` - Switch underlying LLM model dynamically (e.g. `/model claude-3-7-sonnet`).
- `/rag ingest <dir|file>` - Ingest codebases or Markdown docs into ChromaDB.
- `/rag search <query>` - Query top-k semantic vector matches manually.
- `/usage` or `/stats` - Display cumulative token usage, execution time, and estimated API cost.
- `/clear` - Reset current conversation context window.
- `/history` - Display recent agent reasoning and tool execution trajectory.
- `/exit` or `/quit` - Exit REPL.

---

### Mode B: One-Shot Goal Execution

Pass a goal directly to the agent from your terminal:

```bash
ultima run "Scaffold a FastAPI project with 2 endpoints, write tests using pytest, run pytest via terminal, and fix any failing tests until all pass."
```

Or with model override:

```bash
ultima --model claude-3-7-sonnet run "Refactor tests in tests/ to use pytest fixtures."
```

---

### Mode C: Direct RAG Commands

```bash
# Ingest local project codebase into ChromaDB vector database
ultima rag ingest ./src

# Search indexed codebase manually
ultima rag search "database connection setup" --top-k 3
```

---

## 🧪 Running Automated Tests

Run the full pytest suite:

```bash
pytest tests/ -v
```

---

## 💡 Showcase Capability Target

Example execution target demonstrated by UltimaCLI:
1. **Goal**: *"Scaffold a FastAPI app in `app/main.py` with `/health` and `/items` endpoints, write tests in `tests/test_main.py`, run pytest, and ensure all tests pass."*
2. **Step 1**: Agent creates `app/main.py` using `write_file`.
3. **Step 2**: Agent creates `tests/test_main.py` using `write_file`.
4. **Step 3**: Agent runs `pytest` via `execute_bash`.
5. **Step 4**: If any test fails, Agent inspects stderr, fixes code via `write_file`, and re-runs `pytest`.
6. **Step 5**: Agent provides final answer summary after all tests pass.
