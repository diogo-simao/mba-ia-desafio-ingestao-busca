"""Lê o PDF, divide em chunks e grava os embeddings no pgVector."""

import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from providers import (
    ROOT_DIR,
    ConfigError,
    describe_error,
    get_embeddings,
    get_provider,
    get_vector_store,
    require_env,
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def resolve_pdf_path() -> Path:
    path = Path(require_env("PDF_PATH"))
    if not path.is_absolute():
        path = ROOT_DIR / path
    if not path.is_file():
        raise ConfigError(f"PDF não encontrado em {path}. Confira PDF_PATH no arquivo .env.")
    return path


def first_line(pages: list[Document]) -> str:
    """Primeira linha do PDF: numa tabela, é o cabeçalho com o nome das colunas."""
    text = "\n".join(page.page_content for page in pages)
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def ingest_pdf() -> int:
    """Refaz a ingestão do zero e devolve a quantidade de chunks gravados."""
    pdf_path = resolve_pdf_path()
    pages = PyPDFLoader(str(pdf_path)).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = [chunk for chunk in splitter.split_documents(pages) if chunk.page_content.strip()]
    if not chunks:
        raise ConfigError(f"Nenhum texto foi extraído de {pdf_path}.")

    # O cabeçalho só aparece na primeira página. Ele vai no metadado, e não no texto,
    # para não mudar o tamanho do chunk; a busca o recoloca ao montar o contexto.
    header = first_line(pages)
    for chunk in chunks:
        chunk.metadata["header"] = header

    print(f"{len(pages)} páginas lidas, {len(chunks)} chunks. Gerando embeddings ({get_provider()})...")
    ids = [f"{pdf_path.name}-{index}" for index in range(len(chunks))]
    texts = [chunk.page_content for chunk in chunks]
    # Gera os embeddings antes de apagar a collection: se a API falhar, os dados atuais ficam.
    vectors = get_embeddings().embed_documents(texts)
    get_vector_store(reset=True).add_embeddings(
        texts=texts,
        embeddings=vectors,
        metadatas=[chunk.metadata for chunk in chunks],
        ids=ids,
    )
    return len(chunks)


if __name__ == "__main__":
    try:
        total = ingest_pdf()
    except Exception as error:
        sys.exit(f"Falha na ingestão: {describe_error(error)}")
    print(f"Ingestão concluída: {total} chunks gravados.")
