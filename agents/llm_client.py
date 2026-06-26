import os
from langchain_openai import AzureChatOpenAI
from dotenv import load_dotenv

load_dotenv()

_llm: AzureChatOpenAI | None = None


def get_llm(temperature: float = 0.7) -> AzureChatOpenAI:
    global _llm
    if _llm is None:
        _llm = AzureChatOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
            api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
            api_version=os.getenv("OPENAI_API_VERSION", "2024-12-01-preview"),
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", ""),
            temperature=temperature,
            max_tokens=4096,
        )
    return _llm
