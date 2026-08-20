import os
import sys
import asyncio
import inspect
from pathlib import Path
from typing import Dict, Any, List, Callable, Optional, get_type_hints
from ultima.config import config
from ultima.rag import get_rag_engine
from ultima.ui import confirm_destructive_bash


DESTRUCTIVE_PATTERNS = [
    "rm -rf", "rm -r", "rm -f",
    "sudo",
    "dd ",
    "chmod -R", "chown -R",
    "mkfs",
    "> /dev/",
    "shutdown", "reboot",
]


class ToolRegistry:
    """Registry managing tool function schemas and execution dispatching."""

    def __init__(self):
        self._tools: Dict[str, Callable] = {}
        self._schemas: List[Dict[str, Any]] = []

    def register(self, func: Callable):
        """Register a function as an LLM tool."""
        name = func.__name__
        doc = inspect.getdoc(func) or f"Execute tool {name}"
        type_hints = get_type_hints(func)

        sig = inspect.signature(func)
        properties = {}
        required = []

        for param_name, param in sig.parameters.items():
            if param_name in ("return", "self"):
                continue

            param_type = type_hints.get(param_name, str)
            json_type = "string"
            if param_type == int or param_type == Optional[int]:
                json_type = "integer"
            elif param_type == float or param_type == Optional[float]:
                json_type = "number"
            elif param_type == bool:
                json_type = "boolean"
            elif param_type == list or param_type == List[str]:
                json_type = "array"

            properties[param_name] = {
                "type": json_type,
                "description": f"Parameter {param_name}",
            }

            if param.default == inspect.Parameter.empty:
                required.append(param_name)

        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": doc,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

        self._tools[name] = func
        self._schemas.append(schema)
        return func

    def get_schemas(self) -> List[Dict[str, Any]]:
        return self._schemas

    async def execute(self, name: str, args: Dict[str, Any]) -> str:
        if name not in self._tools:
            return f"Error: Tool '{name}' is not registered."

        func = self._tools[name]
        try:
            if inspect.iscoroutinefunction(func):
                res = await func(**args)
            else:
                res = func(**args)
            return str(res)
        except Exception as e:
            return f"Error executing tool '{name}': {str(e)}"


registry = ToolRegistry()


@registry.register
def read_file(path: str, start_line: Optional[int] = 1, end_line: Optional[int] = None) -> str:
    """Read the contents of a local file with optional line range filtering."""
    file_path = Path(path)
    if not file_path.exists():
        return f"Error: File '{path}' does not exist."
    if not file_path.is_file():
        return f"Error: '{path}' is a directory, not a file."

    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()

        total_lines = len(lines)
        start = max(1, start_line or 1)
        end = min(total_lines, end_line) if end_line else total_lines

        selected_lines = lines[start - 1 : end]
        content = "".join([f"{idx + start:4d} | {line}" for idx, line in enumerate(selected_lines)])
        return f"--- File: {path} (Lines {start}-{end} of {total_lines}) ---\n{content}"
    except Exception as e:
        return f"Error reading file '{path}': {str(e)}"


@registry.register
def write_file(path: str, content: str) -> str:
    """Write or overwrite content into a file. Parent directories are created automatically."""
    file_path = Path(path)
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to '{path}'."
    except Exception as e:
        return f"Error writing file '{path}': {str(e)}"


@registry.register
def list_directory(path: str = ".") -> str:
    """List directory contents including files, subdirectories, and sizes."""
    dir_path = Path(path)
    if not dir_path.exists():
        return f"Error: Directory '{path}' does not exist."
    if not dir_path.is_dir():
        return f"Error: '{path}' is not a directory."

    try:
        items = list(dir_path.iterdir())
        dirs = [d.name + "/" for d in items if d.is_dir()]
        files = [f"{f.name} ({f.stat().st_size} bytes)" for f in items if f.is_file()]
        
        output = [f"Directory listing for '{path}':"]
        output.append("Subdirectories:")
        output.extend([f"  [DIR]  {d}" for d in sorted(dirs)] or ["  (none)"])
        output.append("Files:")
        output.extend([f"  [FILE] {f}" for f in sorted(files)] or ["  (none)"])
        return "\n".join(output)
    except Exception as e:
        return f"Error listing directory '{path}': {str(e)}"


@registry.register
async def execute_bash(command: str) -> str:
    """Execute a Bash terminal command with output capture and destructive pattern guards."""
    # Check for destructive commands
    is_destructive = any(pattern in command for pattern in DESTRUCTIVE_PATTERNS)

    if is_destructive and not config.auto_approve_bash:
        # Prompt user if running interactively
        approved = confirm_destructive_bash(command)
        if not approved:
            return f"Command execution denied by user guard: '{command}'"

    try:
        process = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(process.communicate(), timeout=120.0)

        stdout = stdout_bytes.decode("utf-8", errors="ignore")
        stderr = stderr_bytes.decode("utf-8", errors="ignore")

        output = []
        if stdout:
            output.append(f"STDOUT:\n{stdout}")
        if stderr:
            output.append(f"STDERR:\n{stderr}")
        output.append(f"Exit Code: {process.returncode}")

        return "\n".join(output) if output else "Command executed with no output."
    except asyncio.TimeoutError:
        return f"Error: Command '{command}' timed out after 120 seconds."
    except Exception as e:
        return f"Error executing bash command '{command}': {str(e)}"


@registry.register
def rag_search(query: str, top_k: int = 5) -> str:
    """Query the local vector database for semantic codebase/document matches."""
    engine = get_rag_engine()
    results = engine.search(query, top_k=top_k)

    if not results:
        return f"No relevant RAG context found for query: '{query}'"

    output = [f"RAG Semantic Matches for '{query}':"]
    for idx, item in enumerate(results, 1):
        meta = item.get("metadata", {})
        src = meta.get("source", "unknown")
        start = meta.get("start_line", "?")
        end = meta.get("end_line", "?")
        score = item.get("score", 0.0)
        doc = item.get("document", "")
        output.append(f"\n--- Match #{idx} (Score: {score:.4f}) | File: {src}:{start}-{end} ---")
        output.append(doc)

    return "\n".join(output)
