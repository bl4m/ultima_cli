import os
import sys
from typing import List, Dict, Any, Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.text import Text
from rich.prompt import Confirm
from rich.style import Style
from rich.theme import Theme

# Modern theme definition
custom_theme = Theme({
    "info": "cyan bold",
    "warning": "yellow bold",
    "error": "red bold",
    "success": "green bold",
    "brand": "bold magenta",
    "thought": "italic dim bright_white",
    "action": "bold cyan",
    "observation": "bright_blue",
    "dim_text": "dim white",
})

console = Console(theme=custom_theme)

ULTIMA_BANNER = r"""
[bold bright_magenta] ██╗   ██╗██╗  ████████╗██╗███╗   ███╗██████╗ [/bold bright_magenta]
[bold bright_magenta] ██║   ██║██║  ╚══██╔══╝██║████╗ ████║██╔══██╗[/bold bright_magenta]
[bold bright_cyan] ██║   ██║██║     ██║   ██║██╔████╔██║███████║[/bold bright_cyan]
[bold bright_cyan] ██║   ██║██║     ██║   ██║██║╚██╔╝██║██╔══██║[/bold bright_cyan]
[bold bright_blue] ╚██████╔╝███████╗██║   ██║██║ ╚═╝ ██║██║  ██║[/bold bright_blue]
[bold bright_blue]  ╚═════╝ ╚══════╝╚═╝   ╚═╝╚═╝     ╚═╝╚═╝  ╚═╝[/bold bright_blue]
"""


def clear_screen():
    """Clear terminal screen."""
    console.clear()


def print_banner():
    """Clear terminal and display the ULTIMA logo and background badges."""
    clear_screen()
    console.print(ULTIMA_BANNER)

    from ultima.config import config

    reasoning_status = (
        "[black on bright_yellow] REASONING: VISIBLE [/black on bright_yellow]"
        if config.show_reasoning
        else "[black on dim_white] REASONING: HIDDEN [/black on dim_white]"
    )

    badge_line = (
        "[black on bright_magenta] ULTIMA CLI [/black on bright_magenta] "
        "[black on bright_cyan] v0.1.0 [/black on bright_cyan] "
        f"[black on bright_blue] MODEL: {config.model_name} [/black on bright_blue] "
        f"{reasoning_status}"
    )
    console.print(badge_line + "\n")
    console.print("[dim]Type [/dim][bold yellow]/help[/bold yellow][dim] for commands or [/dim][bold yellow]/reasoning[/bold yellow][dim] to toggle thought steps.[/dim]\n")


def erase_last_line():
    """Erase the last terminal prompt line using ANSI escape sequences."""
    sys.stdout.write("\033[1A\033[2K")
    sys.stdout.flush()


def print_user_message(user_input: str):
    """Render user prompt with a sleek Claude-style background badge."""
    console.print(f"\n[black on bright_cyan] USER [/black on bright_cyan] [bold bright_white]{user_input}[/bold bright_white]")


def print_thought(step: int, thought: str):
    from ultima.config import config
    if not config.show_reasoning:
        return

    console.print(
        Panel(
            Markdown(thought),
            title=f"[black on yellow] THINKING • STEP {step} [/black on yellow]",
            border_style="yellow",
            padding=(0, 1),
        )
    )


def print_action(tool_name: str, tool_args: Dict[str, Any]):
    from ultima.config import config
    if not config.show_reasoning:
        return

    args_str = ", ".join(f"{k}={repr(v)}" for k, v in tool_args.items())
    console.print(
        f"\n[black on bright_cyan] ACTION [/black on bright_cyan] "
        f"[bold bright_white]{tool_name}[/bold bright_white]({args_str})"
    )


def print_observation(observation: str, max_lines: int = 20):
    from ultima.config import config
    if not config.show_reasoning:
        return

    lines = observation.splitlines()
    if len(lines) > max_lines:
        truncated = "\n".join(lines[:max_lines]) + f"\n... [truncated {len(lines) - max_lines} lines]"
    else:
        truncated = observation

    console.print(
        Panel(
            truncated,
            title="[black on bright_green] RESULT [/black on bright_green]",
            border_style="bright_green",
            padding=(0, 1),
        )
    )


def print_final_answer(answer: str):
    """Render model response directly without wrapping in a panel box."""
    console.print()
    console.print("[black on bright_magenta] ULTIMA [/black on bright_magenta]")
    console.print(Markdown(answer))
    console.print()


def render_help_table():
    from ultima.config import config

    table = Table(
        title="[black on bright_magenta] ULTIMA COMMAND MATRIX [/black on bright_magenta]",
        show_header=True,
        header_style="black on bright_cyan",
    )
    table.add_column("Category", style="yellow", width=14)
    table.add_column("Command / Tool", style="bold white", width=25)
    table.add_column("Description", style="dim white")

    # Slash commands
    table.add_row("Slash Cmd", "/help", "Display this stylized help table.")
    table.add_row("Slash Cmd", "/model <model_name>", "Switch LLM model on the fly (e.g. gpt-4o, gemini/gemini-3.6-flash).")
    table.add_row("Slash Cmd", "/reasoning", "Toggle showing/hiding step-by-step reasoning thoughts.")
    table.add_row("Slash Cmd", "/rag ingest <path>", "Ingest directory or text file into ChromaDB vector store.")
    table.add_row("Slash Cmd", "/rag search <query>", "Query semantic matches in vector store manually.")
    table.add_row("Slash Cmd", "/usage | /stats", "View token usage, execution time, and estimated API cost.")
    table.add_row("Slash Cmd", "/clear", "Reset current agent conversation context window.")
    table.add_row("Slash Cmd", "/history", "Display agent reasoning & tool execution history.")
    table.add_row("Slash Cmd", "/exit | /quit", "Exit the interactive REPL session.")

    # Agent Tools
    table.add_row("Agent Tool", "read_file(path)", "Read contents of a local file with optional line range.")
    table.add_row("Agent Tool", "write_file(path, content)", "Write or overwrite content into a specified file.")
    table.add_row("Agent Tool", "list_directory(path)", "Discover file tree structure in workspace.")
    table.add_row("Agent Tool", "execute_bash(command)", "Run async Linux/Bash terminal commands safely.")
    table.add_row("Agent Tool", "rag_search(query)", "Autonomous vector search over project context.")

    console.print(table)


def render_usage_table(usage_tracker: Any, current_model: str):
    table = Table(
        title="[black on bright_green] SESSION STATISTICS [/black on bright_green]",
        show_header=True,
        header_style="black on bright_cyan",
    )
    table.add_column("Metric", style="yellow", width=25)
    table.add_column("Value", style="bold white")

    table.add_row("Active LLM Model", f"[bold magenta]{current_model}[/bold magenta]")
    table.add_row("Total Prompt Tokens", f"{usage_tracker.prompt_tokens:,}")
    table.add_row("Total Completion Tokens", f"{usage_tracker.completion_tokens:,}")
    table.add_row("Combined Token Count", f"{usage_tracker.prompt_tokens + usage_tracker.completion_tokens:,}")
    table.add_row("Total Execution Time", f"{usage_tracker.execution_time_seconds:.2f} seconds")
    table.add_row("Agent Tool Calls", f"{usage_tracker.tool_calls_count}")
    table.add_row("Estimated API Cost", f"[bold green]${usage_tracker.total_cost:.5f} USD[/bold green]")

    console.print(table)

    if usage_tracker.model_usage:
        model_table = Table(
            title="[black on bright_cyan] PER-MODEL BREAKDOWN [/black on bright_cyan]",
            show_header=True,
            header_style="black on bright_blue",
        )
        model_table.add_column("Model", style="bold white")
        model_table.add_column("Calls", style="cyan")
        model_table.add_column("Prompt Tokens", style="yellow")
        model_table.add_column("Completion Tokens", style="yellow")
        model_table.add_column("Cost (USD)", style="green")

        for mod, stats in usage_tracker.model_usage.items():
            model_table.add_row(
                mod,
                str(stats["calls"]),
                f"{stats['prompt_tokens']:,}",
                f"{stats['completion_tokens']:,}",
                f"${stats['cost']:.5f}",
            )
        console.print(model_table)


def render_history(history: List[Dict[str, Any]]):
    if not history:
        console.print("[yellow]No agent interaction history found in current context window.[/yellow]")
        return

    table = Table(
        title="[black on bright_yellow] CONTEXT HISTORY TRAJECTORY [/black on bright_yellow]",
        show_header=True,
        header_style="black on bright_cyan",
    )
    table.add_column("Step", style="dim white", width=6)
    table.add_column("Role", style="yellow", width=12)
    table.add_column("Content / Action", style="bold white")

    for idx, item in enumerate(history, 1):
        role = item.get("role", "unknown")
        content = item.get("content", "")
        tool_calls = item.get("tool_calls", None)

        if role == "system":
            continue

        if role == "user":
            table.add_row(str(idx), "[bold green]User[/bold green]", content[:120] + ("..." if len(content) > 120 else ""))
        elif role == "assistant":
            if tool_calls:
                call_strs = [f"{tc.get('function', {}).get('name')}(...)" for tc in tool_calls]
                display_str = f"[Action Call] {', '.join(call_strs)}"
            else:
                display_str = content[:120] + ("..." if len(content) > 120 else "")
            table.add_row(str(idx), "[bold cyan]Assistant[/bold cyan]", display_str)
        elif role == "tool":
            tool_name = item.get("name", "tool")
            table.add_row(str(idx), f"[bold blue]Tool ({tool_name})[/bold blue]", content[:120] + ("..." if len(content) > 120 else ""))

    console.print(table)


def render_rag_search_results(query: str, results: List[Dict[str, Any]]):
    if not results:
        console.print(f"[yellow]No semantic vector matches found for query: '{query}'[/yellow]")
        return

    table = Table(
        title=f"[black on bright_green] RAG RESULTS: '{query}' [/black on bright_green]",
        show_header=True,
        header_style="black on bright_cyan",
    )
    table.add_column("Source File", style="bold yellow", width=30)
    table.add_column("Line Range", style="cyan", width=12)
    table.add_column("Relevance Score", style="magenta", width=15)
    table.add_column("Snippet Preview", style="dim white")

    for item in results:
        meta = item.get("metadata", {})
        source = meta.get("source", "unknown")
        start = meta.get("start_line", "?")
        end = meta.get("end_line", "?")
        score = item.get("score", 0.0)
        snippet = item.get("document", "").replace("\n", " ")[:80] + "..."

        table.add_row(source, f"{start}-{end}", f"{score:.4f}", snippet)

    console.print(table)


def confirm_destructive_bash(command: str) -> bool:
    console.print(f"\n[black on bright_red] WARNING: DESTRUCTIVE ACTION DETECTED [/black on bright_red]")
    console.print(f"Command proposed by agent: [bold yellow]{command}[/bold yellow]")
    return Confirm.ask("[bold red]Do you authorize execution of this command?[/bold red]", default=False)
