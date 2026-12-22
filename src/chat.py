"""Chat no terminal que responde com base no PDF ingerido."""

import sys

from providers import describe_error
from search import search_prompt

EXIT_COMMANDS = {"sair", "exit", "quit"}


def main() -> None:
    try:
        chain = search_prompt()
    except Exception as error:
        sys.exit(f"Não foi possível iniciar o chat: {error}")

    print("Faça sua pergunta (ou digite 'sair' para encerrar):")
    while True:
        try:
            question = input("\nPERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in EXIT_COMMANDS:
            break
        try:
            print(f"RESPOSTA: {chain.invoke(question).strip()}")
        except Exception as error:
            print(f"Erro ao responder: {describe_error(error)}", file=sys.stderr)


if __name__ == "__main__":
    main()
