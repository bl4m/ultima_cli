# UltimaCLI: Technical Architecture & Project Documentation

**UltimaCLI** is a production-grade, modular, autonomous CLI AI Agent written in Python. It serves as a developer showcase project demonstrating ReAct (Reasoning + Acting) loops, dynamic multi-model LLM switching, local vector search (RAG) with ChromaDB, tool calling, interactive shell REPL workflows, and autonomous system execution inside a safety-guarded sandbox.

---

## 🏛️ Project Architecture Overview

UltimaCLI is structured as a modular Python package located in `ultima/`:

```text
ultima_cli/
├── pyproject.toml         # Packaging, entrypoints, and dependency overrides
├── README.md              # Project overview and quickstart guide
├── project.md             # In-depth architectural documentation
├── tests/
│   └── test_agent.py      # Automated test suite (10 unit & integration tests)
└── ultima/
    ├── __init__.py        # Package initialization and version metadata
    ├── main.py            # Typer CLI, prompt_toolkit REPL & slash command routing
    ├── agent.py           # ReAct autonomous loop engine powered by LiteLLM
    ├── config.py          # App settings, token/cost tracking, and API pricing
    ├── ui.py              # Rich console UI, Claude-style badges, and ASCII logo
    ├── tools.py           # ToolRegistry schema generator & tool definitions
    └── rag.py             # SemanticChunker & ChromaDB vector store RAG engine
```

---

## 🤖 How the Agent Works (The ReAct Loop)

The core execution model of UltimaCLI follows the **ReAct (Reasoning + Acting)** paradigm:

```mermaid
flowchart TD
    A[User Input / Prompt] --> B[ReActAgent Context Window]
    B --> C{LiteLLM Completion Call}
    C -->|Native Tool Call Requested| D[Parse Tool Name & Arguments]
    D --> E[ToolRegistry Dispatcher]
    E -->|execute_bash / read_file / etc.| F[Execute Tool Action]
    F --> G[Render RESULT Badge & Observation]
    G --> H[Append Observation to Messages]
    H --> B
    C -->|Final Answer Generated| I[Render ULTIMA Response]
    I --> J[Display Usage Statistics & Cost]
```

### Key ReAct Loop Capabilities:
1. **Context Window Persistence**: Messages are appended to `ReActAgent.messages` across steps.
2. **Tool Execution Loop**: If the LLM generates a tool call (e.g. `read_file`, `execute_bash`), `ReActAgent` dispatches it via `ToolRegistry`, captures `STDOUT`/`STDERR` or tool observations, and feeds the result back into the prompt history.
3. **Loop Repetition Detection**: Tracks consecutive identical tool calls (`last_tool_sig`). If an LLM attempts to call `list_directory(".")` 2 consecutive times in a row, a guidance notice is appended to break tool repetition loops automatically.
4. **Reasoning Toggle (`/reasoning`)**: Reasoning thought boxes can be hidden (default) or shown dynamically on demand.

---

## 📂 File-by-File Technical Deep Dive

### 1. `ultima/main.py` — CLI Entrypoint & Interactive REPL
- **Frameworks**: `Typer`, `prompt_toolkit`, `Rich`.
- **Key Functions**:
  - `main(...)`: Typer callback handling CLI options (`--prompt`, `--model`, `--auto-approve`) and command routing.
  - `repl_loop(agent)`: Asynchronous REPL loop using `prompt_toolkit.PromptSession` with persistent shell history (`~/.ultima_history`) and tab completion.
  - `handle_slash_command(cmd, agent)`: Intercepts slash commands (`/help`, `/model`, `/reasoning`, `/usage`, `/history`, `/clear`, `/rag`).
  - `SlashCommandCompleter`: Custom autocompleter that **only** triggers hints when the input line begins with `/`.

### 2. `ultima/agent.py` — ReAct Agent Engine
- **Frameworks**: `LiteLLM`, `asyncio`, `json`.
- **Key Functions**:
  - `SYSTEM_PROMPT`: Instructs the agent on tool selection, system verification, and concise Markdown answers.
  - `ReActAgent.run(user_goal)`: Main ReAct loop. Executes up to `config.max_iterations` steps, tracking execution time and token consumption.
  - **Model-Specific Guards**:
    - Automatically syncs `GEMINI_API_KEY` / `GOOGLE_API_KEY` and `GROQ_API_KEY`.
    - Omits sampling parameters (`temperature`) for Gemini models (`gemini/`) to eliminate deprecation warnings.

### 3. `ultima/config.py` — Configuration & Usage Accounting
- **Classes**:
  - `UsageTracker`: Tracks total prompt tokens, completion tokens, execution time (seconds), tool calls count, and estimated API cost (USD) per model.
  - `Config`: Global singleton storing active model (`LLM_MODEL`), temperature, ChromaDB directory, auto-approval flags, and reasoning visibility (`show_reasoning`).
- **API Pricing Table**: Maintains cost per 1K tokens for OpenAI (`gpt-4o`), Gemini (`gemini-3.6-flash`, `gemini-2.0-flash`), Groq (`llama-3.3-70b-versatile`), and Claude models.

### 4. `ultima/ui.py` — Claude Code-Style Aesthetics & Console Formatting
- **Frameworks**: `Rich` (Theme, Panel, Table, Markdown, Console).
- **Key Functions**:
  - `clear_screen()`: Clears terminal screen on startup.
  - `print_banner()`: Displays the block `ULTIMA` ASCII logo and background pill status badges.
  - **Claude-Style Pill Badges**:
    - `[USER]`: Cyan background fill badge (`[black on bright_cyan] USER [/black on bright_cyan]`).
    - `[ULTIMA]`: Magenta background fill badge (`[black on bright_magenta] ULTIMA [/black on bright_magenta]`).
    - `[ACTION]`: Cyan background fill badge for tool invocations.
    - `[RESULT]`: Green background fill badge for observations.
    - `[THINKING]`: Yellow background fill badge for agent thoughts.
  - `erase_last_line()`: ANSI escape sequence (`\033[1A\033[2K`) to erase raw prompt lines upon submission for clean rendering.
  - `confirm_destructive_bash(command)`: Safety prompt guard for dangerous bash operations (`rm -rf`, `sudo`, etc.).

### 5. `ultima/tools.py` — Agent Tool Registry & Execution Sandbox
- **Classes**:
  - `ToolRegistry`: Inspects function signatures and docstrings via `inspect` and `get_type_hints` to auto-generate OpenAPI/JSON schemas required by LiteLLM tool calling.
- **Registered Agent Tools**:
  - `read_file(path, start_line, end_line)`: Reads local file contents with optional line range filtering.
  - `write_file(path, content)`: Creates or overwrites files, auto-creating parent directories.
  - `list_directory(path)`: Discovers directory structure with text labels (`[DIR]`, `[FILE]`).
  - `execute_bash(command)`: Runs shell commands via `asyncio.create_subprocess_shell` with 120s timeouts and destructive pattern protection.
  - `rag_search(query, top_k)`: Queries the local vector database.

### 6. `ultima/rag.py` — Vector Store & Semantic RAG Engine
- **Frameworks**: `ChromaDB` (Persistent local client), `sentence-transformers` / default embeddings.
- **Classes**:
  - `SemanticChunker`: Splits documents into overlapping text chunks with line range metadata (`start_line`, `end_line`, `source`).
  - `RAGEngine`: Manages ChromaDB collection `ultima_knowledge_base`, indexing files/directories and executing cosine similarity search queries.

---

## ⚡ Available Slash Commands

| Slash Command | Usage / Example | Description |
| :--- | :--- | :--- |
| `/help` | `/help` | Display the stylized command matrix table. |
| `/model` | `/model gemini/gemini-3.6-flash` | Switch LLM model dynamically on the fly. |
| `/reasoning` | `/reasoning` | Toggle showing or hiding step-by-step reasoning thoughts. |
| `/rag ingest` | `/rag ingest .` | Index current directory or file into ChromaDB vector store. |
| `/rag search` | `/rag search "query"` | Perform manual semantic vector search over ingested docs. |
| `/usage` | `/usage` or `/stats` | View session token usage, time, tool calls, and API cost. |
| `/clear` | `/clear` | Reset agent context window history. |
| `/history` | `/history` | Display full agent trajectory history. |
| `/exit` | `/exit` or `/quit` | Exit the REPL session. |

---

## 🛠️ Global System Installation

Installed globally via `uv` using Python 3.13:

```zsh
# Install globally in editable mode:
uv tool install --python 3.13 --editable /Users/applee/isteProject/ultima_cli

# Launch REPL from any directory:
ultima repl

# Or run one-shot autonomous goal:
ultima run "Create a python script that computes prime numbers"
```
