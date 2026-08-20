import os
import sys
import json
import time
import asyncio
import re
from typing import List, Dict, Any, Optional, Tuple
import logging
import litellm

# Disable litellm verbose telemetry logging & warnings
litellm.suppress_debug_info = True
litellm.set_verbose = False
logging.getLogger("LiteLLM").setLevel(logging.ERROR)

from ultima.config import config
from ultima.tools import registry
from ultima.ui import (
    console,
    print_thought,
    print_action,
    print_observation,
    print_final_answer,
)


SYSTEM_PROMPT = """You are UltimaCLI, an expert autonomous AI software architect and system agent.
You operate in a ReAct (Reasoning + Acting) loop to accomplish multi-step developer goals.

Tool Capabilities:
- read_file(path, start_line, end_line): Inspect local source files.
- write_file(path, content): Create or update source code and config files.
- list_directory(path): Discover workspace file structure.
- execute_bash(command): Execute terminal commands (git, pytest, python, npm, etc.).
- rag_search(query): Query local vector database for code and document context.

Instructions:
1. For simple greetings, questions, or general conversation, respond directly without calling any tools.
2. Only use file or directory tools when specifically needed to inspect or write project files.
3. Do NOT call the same tool repeatedly with identical arguments if you already have the output.
4. After completing the requested task, provide your final answer immediately.
"""


class ReActAgent:
    """Core ReAct Agent loop handler using LiteLLM."""

    def __init__(self, system_prompt: str = SYSTEM_PROMPT):
        self.system_prompt = system_prompt
        self.messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]

    def clear_history(self):
        """Reset the conversation message context window."""
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def get_history(self) -> List[Dict[str, Any]]:
        """Return the current context window history."""
        return self.messages

    async def run(self, user_goal: str) -> str:
        """Run the ReAct autonomous loop for a given goal."""
        self.messages.append({"role": "user", "content": user_goal})
        tools_schema = registry.get_schemas()
        
        step_count = 0
        final_answer = ""
        last_tool_sig = None
        repeat_count = 0

        while step_count < config.max_iterations:
            step_count += 1
            start_time = time.time()

            extra_completion_kwargs = {}
            if config.model_name.startswith("gemini/"):
                gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
                if gemini_key:
                    extra_completion_kwargs["api_key"] = gemini_key
            elif config.model_name.startswith("groq/"):
                groq_key = os.getenv("GROQ_API_KEY")
                if groq_key:
                    extra_completion_kwargs["api_key"] = groq_key

            completion_params = {
                "model": config.model_name,
                "messages": self.messages,
                "tools": tools_schema if tools_schema else None,
                **extra_completion_kwargs,
            }
            # Omit temperature for Gemini models to avoid deprecation warnings
            if not config.model_name.startswith("gemini/"):
                completion_params["temperature"] = config.temperature

            try:
                with console.status(f"[bold cyan]Agent reasoning with model '{config.model_name}' (Step {step_count})...[/bold cyan]"):
                    response = await asyncio.to_thread(
                        litellm.completion,
                        **completion_params,
                    )
            except Exception as e:
                err_msg = f"LLM API Error using model '{config.model_name}': {str(e)}"
                console.print(f"[bold red]{err_msg}[/bold red]")
                return err_msg

            elapsed = time.time() - start_time
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
            completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
            
            config.usage.record_usage(
                model=config.model_name,
                prompt_t=prompt_tokens,
                completion_t=completion_tokens,
                elapsed_sec=elapsed,
            )

            choice = response.choices[0]
            message = choice.message
            content = message.content or ""
            tool_calls = getattr(message, "tool_calls", None)

            # Check native tool calls
            if tool_calls:
                # Add assistant message to history
                assistant_msg = {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
                self.messages.append(assistant_msg)

                if content:
                    print_thought(step_count, content)

                for tc in tool_calls:
                    config.usage.tool_calls_count += 1
                    func_name = tc.function.name
                    try:
                        func_args = json.loads(tc.function.arguments)
                    except Exception:
                        func_args = {}

                    print_action(func_name, func_args)
                    
                    with console.status(f"[bold green]Executing tool {func_name}...[/bold green]"):
                        obs = await registry.execute(func_name, func_args)

                    current_sig = f"{func_name}:{json.dumps(func_args, sort_keys=True)}"
                    if current_sig == last_tool_sig:
                        repeat_count += 1
                        if repeat_count >= 2:
                            obs += "\n[Notice: You have already executed this tool with identical parameters. Please conclude and provide your final answer.]"
                    else:
                        last_tool_sig = current_sig
                        repeat_count = 1

                    print_observation(obs)

                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": func_name,
                        "content": obs,
                    })

                continue

            # Check text fallback for ReAct parsing (e.g. Action: func_name, Action Input: {...})
            parsed_action = self._parse_text_action(content)
            if parsed_action:
                thought, func_name, func_args = parsed_action
                self.messages.append({"role": "assistant", "content": content})

                if thought:
                    print_thought(step_count, thought)

                config.usage.tool_calls_count += 1
                print_action(func_name, func_args)

                with console.status(f"[bold green]Executing tool {func_name}...[/bold green]"):
                    obs = await registry.execute(func_name, func_args)

                print_observation(obs)

                self.messages.append({
                    "role": "user",
                    "content": f"Observation from '{func_name}':\n{obs}"
                })
                continue

            # No tool calls -> Agent reached final response
            self.messages.append({"role": "assistant", "content": content})
            final_answer = content
            print_final_answer(final_answer)
            break

        if step_count >= config.max_iterations and not final_answer:
            final_answer = f"Reached maximum ReAct loop iteration limit ({config.max_iterations})."
            console.print(f"[bold yellow]{final_answer}[/bold yellow]")

        return final_answer

    def _parse_text_action(self, text: str) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        """Fallback parser for non-native function calling models formatted as ReAct text."""
        action_match = re.search(r"Action:\s*([a-zA-Z0-9_]+)", text)
        input_match = re.search(r"Action Input:\s*(\{.*\}|[^\n]+)", text, re.DOTALL)

        if action_match:
            func_name = action_match.group(1).strip()
            thought = text.split("Action:")[0].replace("Thought:", "").strip()
            args_str = input_match.group(1).strip() if input_match else "{}"

            try:
                func_args = json.loads(args_str)
            except Exception:
                func_args = {"command": args_str} if func_name == "execute_bash" else {"path": args_str}

            return thought, func_name, func_args

        return None
