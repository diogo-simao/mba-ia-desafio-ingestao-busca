# Ingestão e busca semântica com LangChain e Postgres

CLI que responde perguntas com base apenas no conteúdo de um PDF. A ingestão divide o PDF em chunks e grava os embeddings no PostgreSQL com pgVector. O chat busca os trechos mais próximos da pergunta e os envia a uma LLM.

Desafio técnico do MBA em Engenharia de Software com IA da Full Cycle.

## Pré-requisitos

- Python 3.12
- Docker com Docker Compose
- Uma chave de API da OpenAI ou do Google Gemini (ou o Ollama, para rodar sem chave)

## Como executar

1. Crie o ambiente virtual e instale as dependências:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Crie o `.env` e preencha `OPENAI_API_KEY` **ou** `GOOGLE_API_KEY`:

```bash
cp .env.example .env
```

3. Suba o banco de dados:

```bash
docker compose up -d
```

4. Faça a ingestão do PDF:

```bash
python src/ingest.py
```

5. Abra o chat (digite `sair` para encerrar):

```bash
python src/chat.py
```

Exemplo:

```
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de R$ 10.000.000,00.

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

A redação da resposta varia conforme o modelo.

## Configuração

| Variável | Para que serve |
| --- | --- |
| `LLM_PROVIDER` | `openai`, `gemini` ou `ollama`. Vazio, usa o provedor da chave preenchida (OpenAI primeiro) |
| `OPENAI_API_KEY`, `OPENAI_EMBEDDING_MODEL`, `OPENAI_LLM_MODEL` | Chave e modelos da OpenAI |
| `GOOGLE_API_KEY`, `GOOGLE_EMBEDDING_MODEL`, `GOOGLE_LLM_MODEL` | Chave e modelos do Gemini |
| `OLLAMA_BASE_URL`, `OLLAMA_EMBEDDING_MODEL`, `OLLAMA_LLM_MODEL` | Endereço e modelos do Ollama |
| `POSTGRES_PORT` | Porta do banco na máquina. Se mudar, ajuste também a `DATABASE_URL` |
| `DATABASE_URL` | Conexão com o PostgreSQL |
| `PG_VECTOR_COLLECTION_NAME` | Nome da collection no pgVector |
| `PDF_PATH` | Caminho do PDF, absoluto ou relativo à raiz do projeto |

**Trocou de provedor ou de modelo de embeddings?** Rode `python src/ingest.py` de novo. Cada execução apaga a collection e refaz a ingestão do zero, porque vetores de modelos diferentes não são comparáveis.

**Usando o plano gratuito do Gemini?** A ingestão consome quase toda a cota de tokens por minuto. Se o chat avisar sobre limite de uso logo depois dela, aguarde um minuto e pergunte de novo.

### Rodar sem chave, com Ollama

```bash
ollama pull bge-m3
ollama pull qwen2.5:3b
```

Depois, defina `LLM_PROVIDER=ollama` no `.env`. Serve para testar o fluxo, mas o modelo de 3B às vezes erra a leitura da tabela.

## Como funciona

- **Ingestão (`src/ingest.py`)**: lê o PDF com `PyPDFLoader`, divide em chunks de 1000 caracteres com overlap de 150 e grava os embeddings no pgVector.
- **Busca (`src/search.py`)**: vetoriza a pergunta, busca os 10 chunks mais próximos, monta o prompt e chama a LLM.
- **Chat (`src/chat.py`)**: lê as perguntas no terminal e mostra as respostas.
- **Provedores (`src/providers.py`)**: lê o `.env` e cria os modelos e a conexão com o banco.

O PDF é uma tabela, e o cabeçalho com o nome das colunas só aparece na primeira página. Sem ele, a LLM recebe linhas como `Empresa X R$ 1.000,00 1990` sem saber o que é cada valor. Por isso a ingestão guarda o cabeçalho no metadado de cada chunk, e a busca o coloca antes do trecho ao montar o contexto.

## Encerrar

```bash
docker compose down
```

Use `docker compose down -v` para apagar também os dados do banco.
