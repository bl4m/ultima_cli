from setuptools import setup, find_packages

setup(
    name="ultima-cli",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "typer[all]>=0.9.0",
        "rich>=13.7.0",
        "prompt_toolkit>=3.0.40",
        "litellm>=1.30.0",
        "chromadb>=0.4.22",
        "pydantic>=2.0.0",
        "python-dotenv>=1.0.0",
        "google-generativeai>=0.4.0",
        "google-cloud-aiplatform>=1.38.0",
    ],
    entry_points={
        "console_scripts": [
            "ultima=ultima.main:app",
        ],
    },
    python_requires=">=3.10",
)
