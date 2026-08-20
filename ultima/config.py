import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

# Ensure GEMINI_API_KEY and GOOGLE_API_KEY are synchronized for LiteLLM
gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if gemini_key:
    os.environ["GEMINI_API_KEY"] = gemini_key
    os.environ["GOOGLE_API_KEY"] = gemini_key

# Estimated pricing per 1K tokens (Prompt / Completion) in USD
MODEL_PRICING: Dict[str, Dict[str, float]] = {
    # OpenAI Models
    "gpt-4o": {"input": 0.0025 / 1000, "output": 0.0100 / 1000},
    "gpt-4o-mini": {"input": 0.00015 / 1000, "output": 0.0006 / 1000},
    "gpt-4-turbo": {"input": 0.0100 / 1000, "output": 0.0300 / 1000},
    # Anthropic Models
    "claude-3-7-sonnet": {"input": 0.0030 / 1000, "output": 0.0150 / 1000},
    "claude-3-5-sonnet": {"input": 0.0030 / 1000, "output": 0.0150 / 1000},
    "claude-3-haiku": {"input": 0.00025 / 1000, "output": 0.00125 / 1000},
    # Google Gemini Models
    "gemini/gemini-3.6-flash": {"input": 0.0001 / 1000, "output": 0.0004 / 1000},
    "gemini/gemini-2.5-flash": {"input": 0.0001 / 1000, "output": 0.0004 / 1000},
    "gemini/gemini-2.0-flash": {"input": 0.0001 / 1000, "output": 0.0004 / 1000},
    "gemini/gemini-1.5-pro": {"input": 0.00125 / 1000, "output": 0.0050 / 1000},
    "gemini/gemini-1.5-flash": {"input": 0.000075 / 1000, "output": 0.0003 / 1000},
    # Groq Models
    "groq/llama-3.3-70b-versatile": {"input": 0.00059 / 1000, "output": 0.00079 / 1000},
    "groq/llama3-70b-8192": {"input": 0.00059 / 1000, "output": 0.00079 / 1000},
    "groq/mixtral-8x7b-32768": {"input": 0.00024 / 1000, "output": 0.00024 / 1000},
    "groq/deepseek-r1-distill-llama-70b": {"input": 0.00075 / 1000, "output": 0.00099 / 1000},
}

DEFAULT_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
DEFAULT_CHROMA_DIR = os.getenv("CHROMA_DB_DIR", str(Path.home() / ".ultima_cli" / "chroma_db"))


@dataclass
class UsageTracker:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost: float = 0.0
    execution_time_seconds: float = 0.0
    tool_calls_count: int = 0
    model_usage: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def record_usage(self, model: str, prompt_t: int, completion_t: int, elapsed_sec: float = 0.0):
        self.prompt_tokens += prompt_t
        self.completion_tokens += completion_t
        self.execution_time_seconds += elapsed_sec

        pricing = MODEL_PRICING.get(model, {"input": 0.002 / 1000, "output": 0.008 / 1000})
        cost = (prompt_t * pricing["input"]) + (completion_t * pricing["output"])
        self.total_cost += cost

        if model not in self.model_usage:
            self.model_usage[model] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost": 0.0,
                "calls": 0,
            }
        self.model_usage[model]["prompt_tokens"] += prompt_t
        self.model_usage[model]["completion_tokens"] += completion_t
        self.model_usage[model]["cost"] += cost
        self.model_usage[model]["calls"] += 1

    def reset(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_cost = 0.0
        self.execution_time_seconds = 0.0
        self.tool_calls_count = 0
        self.model_usage.clear()


@dataclass
class Config:
    model_name: str = DEFAULT_MODEL
    temperature: float = 0.2
    max_iterations: int = 15
    chroma_db_dir: str = DEFAULT_CHROMA_DIR
    auto_approve_bash: bool = False
    show_reasoning: bool = False  # Hidden by default
    verbose: bool = True
    usage: UsageTracker = field(default_factory=UsageTracker)

    def set_model(self, model_name: str):
        self.model_name = model_name

    def toggle_reasoning(self) -> bool:
        self.show_reasoning = not self.show_reasoning
        return self.show_reasoning

    def get_api_key_status(self) -> Dict[str, bool]:
        return {
            "OpenAI": bool(os.getenv("OPENAI_API_KEY")),
            "Anthropic": bool(os.getenv("ANTHROPIC_API_KEY")),
            "Google Gemini": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
            "Groq": bool(os.getenv("GROQ_API_KEY")),
        }


# Global singleton configuration
config = Config()
