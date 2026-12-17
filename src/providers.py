"""Configuração e fábricas compartilhadas pela ingestão e pela busca."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_postgres import PGVector

ROOT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(ROOT_DIR / ".env")


class ConfigError(RuntimeError):
    """Configuração ausente ou inválida no .env."""


def describe_error(error: Exception) -> str:
    """Troca o erro longo de limite de uso por um aviso curto; mantém os demais."""
    text = str(error)
    if "429" in text or "quota" in text.lower():
        return "o provedor recusou por limite de uso. Aguarde um minuto e tente de novo."
    return text


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigError(f"Defina a variável {name} no arquivo .env.")
    return value


def get_provider() -> str:
    """Usa LLM_PROVIDER ou, se estiver vazio, a chave de API que foi preenchida."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if not provider:
        if os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        elif os.getenv("GOOGLE_API_KEY"):
            provider = "gemini"
        else:
            raise ConfigError("Preencha OPENAI_API_KEY ou GOOGLE_API_KEY no arquivo .env.")
    if provider not in ("openai", "gemini", "ollama"):
        raise ConfigError(f"LLM_PROVIDER inválido: {provider!r}. Use openai, gemini ou ollama.")
    return provider


def get_embeddings() -> Embeddings:
    provider = get_provider()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=require_env("OPENAI_EMBEDDING_MODEL"),
            api_key=require_env("OPENAI_API_KEY"),
        )
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=require_env("GOOGLE_EMBEDDING_MODEL"),
            google_api_key=require_env("GOOGLE_API_KEY"),
            transport="rest",
        )
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(
        model=require_env("OLLAMA_EMBEDDING_MODEL"),
        base_url=require_env("OLLAMA_BASE_URL"),
    )


def get_llm() -> BaseChatModel:
    provider = get_provider()
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=require_env("OPENAI_LLM_MODEL"),
            api_key=require_env("OPENAI_API_KEY"),
            timeout=60,
        )
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=require_env("GOOGLE_LLM_MODEL"),
            google_api_key=require_env("GOOGLE_API_KEY"),
            transport="rest",
            timeout=60,
        )
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=require_env("OLLAMA_LLM_MODEL"),
        base_url=require_env("OLLAMA_BASE_URL"),
        temperature=0,
        # O padrão do Ollama cortaria os 10 chunks sem avisar.
        num_ctx=8192,
        client_kwargs={"timeout": 180},
    )


def get_vector_store(*, reset: bool = False) -> PGVector:
    """Abre a collection; com reset=True, apaga o conteúdo anterior."""
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=require_env("PG_VECTOR_COLLECTION_NAME"),
        connection=require_env("DATABASE_URL"),
        use_jsonb=True,
        pre_delete_collection=reset,
    )
