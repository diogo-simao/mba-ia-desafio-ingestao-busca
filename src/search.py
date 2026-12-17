"""Busca semântica no pgVector e montagem da chain de resposta."""

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from providers import get_llm, get_vector_store

TOP_K = 10

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def format_chunk(document: Document) -> str:
    """Põe o cabeçalho da tabela antes do trecho, para a LLM saber o que é cada coluna."""
    header = document.metadata.get("header", "")
    if not header or document.page_content.startswith(header):
        return document.page_content
    return f"{header}\n{document.page_content}"


def message_text(message: AIMessage) -> str:
    """Junta todas as partes da resposta: o Gemini às vezes a devolve em pedaços,
    e o StrOutputParser ficaria só com o primeiro."""
    return message.text()


def search_prompt(question: str | None = None) -> Runnable | str:
    """Devolve a chain pronta ou, quando recebe uma pergunta, a própria resposta."""
    store = get_vector_store()

    def retrieve_context(query: str) -> str:
        results = store.similarity_search_with_score(query, k=TOP_K)
        if not results:
            raise RuntimeError("O banco está vazio. Rode antes: python src/ingest.py")
        return "\n\n".join(format_chunk(document) for document, _score in results)

    chain = (
        {"contexto": RunnableLambda(retrieve_context), "pergunta": RunnablePassthrough()}
        | PromptTemplate.from_template(PROMPT_TEMPLATE)
        | get_llm()
        | RunnableLambda(message_text)
    )
    return chain.invoke(question) if question else chain
