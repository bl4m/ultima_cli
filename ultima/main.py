import os
import sys
import asyncio
from pathlib import Path
from typing import Optional
import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.styles import Style

from ultima.__init__ import __version__
from ultima.config import config
from ultima.agent import ReActAgent
from ultima.rag import get_rag_engine
from ultima.ui import (
    console,
    print_banner,
    erase_last_line,
    print_user_message,
    render_help_table,
    render_usage_table,
    render_history,
    render_rag_search_results,
)

app = typer.Typer(
    name="ultima",
    help="UltimaCLI: Production-Grade CLI AI Agent with RAG, Tool Calling & Multi-Model Switching.",
    add_completion=False,
)

rag_app = typer.Typer(help="Manage local ChromaDB RAG vector store index.")
app.add_typer(rag_app, name="rag")

from prompt_toolkit.completion import Completer, Completion

# Custom Slash Command Completer that ONLY activates when prompt starts with '/'
class SlashCommandCompleter(Completer):
    def __init__(self, commands: list[str]):
        self.commands = commands

    def get_completions(self, document, complete_event):
        text_before_cursor = document.text_before_cursor
        # Only suggest hints if line starts with '/'
        if text_before_cursor.lstrip().startswith("/"):
            text = text_before_cursor.lstrip()
            for cmd in self.commands:
                if cmd.startswith(text):
                    yield Completion(cmd, start_position=-len(text))

SLASH_COMMANDS = [
    "/help",
    "/model ",
    "/reasoning",
    "/rag ingest ",
    "/rag search ",
    "/usage",
    "/stats",
    "/clear",
    "/history",
    "/exit",
    "/quit",
]

slash_completer = SlashCommandCompleter(SLASH_COMMANDS)
prompt_style = Style.from_dict({
    "prompt": "bold magenta",
    "model": "bold cyan",
})


def handle_slash_command(command_str: str, agent: ReActAgent) -> bool:
    """Process REPL slash commands. Returns True if command was handled, False otherwise."""
    parts = command_str.strip().split(maxsplit=2)
    cmd = parts[0].lower()

    if cmd in ("/exit", "/quit"):
        console.print("[bold yellow]Exiting UltimaCLI REPL. Goodbye![/bold yellow]")
        sys.exit(0)

    if cmd in ("/help", "/?"):
        render_help_table()
        return True

    if cmd in ("/reasoning", "/think", "/verbose"):
        state = config.toggle_reasoning()
        status_msg = "[bold green]ENABLED (Reasoning steps will be shown)[/bold green]" if state else "[bold yellow]HIDDEN (Reasoning steps will be hidden)[/bold yellow]"
        console.print(f"\n[black on bright_magenta] REASONING [/black on bright_magenta] {status_msg}\n")
        return True

    if cmd == "/model":
        if len(parts) < 2:
            console.print(f"[yellow]Current LLM Model:[/yellow] [bold cyan]{config.model_name}[/bold cyan]")
            console.print("[dim]Usage: /model <model_name> (e.g. gpt-4o, gemini/gemini-3.6-flash, groq/llama-3.3-70b-versatile, claude-3-7-sonnet)[/dim]")
        else:
            new_model = parts[1].strip()
            config.set_model(new_model)
            console.print(f"[bold green]LLM Model switched to:[/bold green] [bold cyan]{new_model}[/bold cyan]")
        return True

    if cmd in ("/usage", "/stats"):
        render_usage_table(config.usage, config.model_name)
        return True

    if cmd == "/clear":
        agent.clear_history()
        console.print("[bold green]Conversation context window cleared.[/bold green]")
        return True

    if cmd == "/history":
        render_history(agent.get_history())
        return True

    if cmd == "/rag":
        if len(parts) < 2:
            console.print("[yellow]Usage: /rag <ingest|search> [args][/yellow]")
            return True

        subcmd = parts[1].lower()
        if subcmd == "ingest":
            if len(parts) < 3:
                console.print("[yellow]Usage: /rag ingest <directory|file>[/yellow]")
            else:
                target_path = parts[2].strip()
                rag_engine = get_rag_engine()
                with console.status(f"[cyan]Ingesting {target_path} into ChromaDB...[/cyan]"):
                    chunks = rag_engine.ingest_directory(target_path)
                console.print(f"[bold green]Ingested {chunks} text chunks into ChromaDB vector store.[/bold green]")
            return True

        elif subcmd == "search":
            if len(parts) < 3:
                console.print("[yellow]Usage: /rag search <query>[/yellow]")
            else:
                query = parts[2].strip()
                rag_engine = get_rag_engine()
                results = rag_engine.search(query)
                render_rag_search_results(query, results)
            return True

    console.print(f"[bold red]Unknown slash command: '{cmd}'. Type /help for available commands.[/bold red]")
    return True


async def repl_loop(agent: ReActAgent):
    """Run interactive REPL session using prompt_toolkit."""
    history_file = os.path.expanduser("~/.ultima_history")
    session = PromptSession(history=FileHistory(history_file), completer=slash_completer)

    print_banner()

    while True:
        try:
            prompt_text = [
                ("class:prompt", "❯ "),
            ]
            user_input = await asyncio.to_thread(session.prompt, prompt_text, style=prompt_style)
            user_input = user_input.strip()

            if not user_input:
                continue

            # Replace raw input prompt with styled USER badge line
            erase_last_line()
            print_user_message(user_input)

            if user_input.startswith("/"):
                handle_slash_command(user_input, agent)
                continue

            # Run autonomous agent loop for user goal
            await agent.run(user_input)

        except (KeyboardInterrupt, EOFError):
            console.print("\n[bold yellow]Exiting REPL session.[/bold yellow]")
            break


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="One-shot agent execution goal prompt."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model override."),
    auto_approve: bool = typer.Option(False, "--auto-approve", "-y", help="Auto-approve destructive bash commands."),
):
    """UltimaCLI Entrypoint: run one-shot prompts or launch continuous REPL."""
    if model:
        config.set_model(model)
    if auto_approve:
        config.auto_approve_bash = True

    if ctx.invoked_subcommand is not None:
        return

    agent = ReActAgent()

    if prompt:
        print_banner()
        print_user_message(prompt)
        asyncio.run(agent.run(prompt))
    else:
        asyncio.run(repl_loop(agent))


@app.command(name="run")
def run_goal(
    goal: str = typer.Argument(..., help="Goal for UltimaCLI agent to accomplish."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model override."),
):
    """Execute a single goal prompt autonomously."""
    if model:
        config.set_model(model)
    print_banner()
    print_user_message(goal)
    agent = ReActAgent()
    asyncio.run(agent.run(goal))


@app.command(name="repl")
def start_repl(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model override."),
):
    """Start an interactive REPL shell session."""
    if model:
        config.set_model(model)
    agent = ReActAgent()
    asyncio.run(repl_loop(agent))


@rag_app.command(name="ingest")
def rag_ingest(
    path: str = typer.Argument(..., help="Directory or file path to ingest."),
):
    """Ingest codebases or document files into ChromaDB vector store."""
    engine = get_rag_engine()
    with console.status(f"[cyan]Ingesting {path}...[/cyan]"):
        count = engine.ingest_directory(path)
    console.print(f"[bold green]✔ Ingested {count} chunks into ChromaDB local vector store.[/bold green]")


@rag_app.command(name="search")
def rag_search_cmd(
    query: str = typer.Argument(..., help="Semantic query string."),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Top-K matches to return."),
):
    """Search ChromaDB local vector store for semantic matches."""
    engine = get_rag_engine()
    results = engine.search(query, top_k=top_k)
    render_rag_search_results(query, results)


if __name__ == "__main__":
    app()
