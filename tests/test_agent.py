import os
import pytest
import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

from ultima.config import Config, UsageTracker, config
from ultima.tools import read_file, write_file, list_directory, execute_bash, registry
from ultima.rag import SemanticChunker, RAGEngine
from ultima.agent import ReActAgent
from ultima.main import handle_slash_command


@pytest.fixture
def tmp_workspace(tmp_path):
    """Fixture providing a clean temporary directory for tests."""
    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(original_cwd)


def test_config_and_usage():
    cfg = Config()
    assert cfg.model_name == "gpt-4o" or cfg.model_name is not None
    
    cfg.set_model("gemini/gemini-2.0-flash")
    assert cfg.model_name == "gemini/gemini-2.0-flash"

    cfg.set_model("groq/llama-3.3-70b-versatile")
    assert cfg.model_name == "groq/llama-3.3-70b-versatile"

    usage = UsageTracker()
    usage.record_usage("gemini/gemini-2.0-flash", 100, 50, 1.5)
    usage.record_usage("groq/llama-3.3-70b-versatile", 200, 100, 2.0)
    assert usage.prompt_tokens == 300
    assert usage.completion_tokens == 150
    assert usage.execution_time_seconds == 3.5
    assert usage.total_cost > 0.0

    usage.reset()
    assert usage.prompt_tokens == 0
    assert usage.total_cost == 0.0


def test_file_tools(tmp_workspace):
    test_file = tmp_workspace / "sample.txt"
    
    # Test write_file
    res_write = write_file(str(test_file), "Line 1\nLine 2\nLine 3\n")
    assert "Successfully wrote" in res_write
    assert test_file.exists()

    # Test read_file
    res_read = read_file(str(test_file), start_line=1, end_line=2)
    assert "Line 1" in res_read
    assert "Line 2" in res_read
    assert "Line 3" not in res_read

    # Test list_directory
    res_dir = list_directory(str(tmp_workspace))
    assert "sample.txt" in res_dir


@pytest.mark.asyncio
async def test_execute_bash_safe():
    res = await execute_bash("echo 'Hello Ultima'")
    assert "Hello Ultima" in res
    assert "Exit Code: 0" in res


@pytest.mark.asyncio
async def test_execute_bash_destructive_denied():
    with patch("ultima.tools.confirm_destructive_bash", return_value=False):
        res = await execute_bash("rm -rf /tmp/test_dir")
        assert "denied by user guard" in res


def test_semantic_chunker(tmp_workspace):
    test_file = tmp_workspace / "code.py"
    content = "\n".join([f"def func_{i}(): pass" for i in range(50)])
    test_file.write_text(content, encoding="utf-8")

    chunks = SemanticChunker.chunk_file(str(test_file), chunk_size=200, overlap=50)
    assert len(chunks) > 0
    assert "def func_0" in chunks[0]["text"]
    assert chunks[0]["metadata"]["source"] == str(test_file.resolve())


from chromadb import EmbeddingFunction


class DummyEmbeddingFunction(EmbeddingFunction):
    def __init__(self):
        super().__init__()

    def __call__(self, input: list) -> list:
        return [[float(len(t) % 10) / 10.0] * 16 for t in input]

    def name(self) -> str:
        return "default"

    def get_config(self) -> dict:
        return {}


def test_rag_engine(tmp_workspace):
    db_dir = tmp_workspace / "chroma_test"
    rag = RAGEngine(db_dir=str(db_dir))
    rag.collection = rag.client.get_or_create_collection(
        name="ultima_knowledge",
        embedding_function=DummyEmbeddingFunction(),
    )
    
    doc_file = tmp_workspace / "docs.md"
    doc_file.write_text("# FastApi Setup Guide\nFastAPI is a modern high performance web framework for building APIs with Python.", encoding="utf-8")

    count = rag.ingest_file(str(doc_file))
    assert count > 0

    results = rag.search("FastAPI framework", top_k=2)
    assert len(results) > 0
    assert "FastAPI" in results[0]["document"]


def test_react_agent_init_and_history():
    agent = ReActAgent()
    assert len(agent.get_history()) == 1  # System prompt
    assert agent.get_history()[0]["role"] == "system"

    agent.messages.append({"role": "user", "content": "Test query"})
    assert len(agent.get_history()) == 2

    agent.clear_history()
    assert len(agent.get_history()) == 1


def test_text_action_parser():
    agent = ReActAgent()
    sample_text = """Thought: I need to check directory contents.
Action: list_directory
Action Input: {"path": "."}"""

    res = agent._parse_text_action(sample_text)
    assert res is not None
    thought, func_name, func_args = res
    assert "check directory" in thought
    assert func_name == "list_directory"
    assert func_args == {"path": "."}


@pytest.mark.asyncio
async def test_agent_run_mocked_llm():
    agent = ReActAgent()

    mock_choice = MagicMock()
    mock_choice.message.content = "I will finish the goal now."
    mock_choice.message.tool_calls = None
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage = MagicMock(prompt_tokens=50, completion_tokens=20)

    with patch("litellm.completion", return_value=mock_response):
        result = await agent.run("Say hello")
        assert "finish the goal" in result


def test_slash_command_handler():
    agent = ReActAgent()
    
    # Test /model
    assert handle_slash_command("/model gpt-4o-mini", agent) is True
    assert config.model_name == "gpt-4o-mini"

    # Test /reasoning
    initial_reasoning = config.show_reasoning
    assert handle_slash_command("/reasoning", agent) is True
    assert config.show_reasoning != initial_reasoning

    # Test /clear
    agent.messages.append({"role": "user", "content": "hello"})
    assert handle_slash_command("/clear", agent) is True
    assert len(agent.get_history()) == 1

    # Test /usage & /history
    assert handle_slash_command("/usage", agent) is True
    assert handle_slash_command("/history", agent) is True
