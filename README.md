# RagChat

Chat com documentos usando RAG (Retrieval-Augmented Generation), construído com **LangChain**, **LlamaIndex**, **Streamlit** e **Ollama** local.

## Arquitetura

O projeto segue arquitetura hexagonal (ports & adapters), separando regras de negócio de detalhes de infraestrutura:

```
src/ragchat/
├── domain/            # modelos e contratos (ports), sem dependências externas
│   ├── models.py
│   └── ports.py
├── application/        # casos de uso, orquestram os ports
│   ├── ingest_service.py
│   └── chat_service.py
├── infrastructure/      # adapters concretos
│   ├── llamaindex_index.py   # indexação e busca vetorial (LlamaIndex + Qdrant)
│   ├── langchain_chat.py     # geração de respostas (LangChain + Ollama)
│   └── document_loader.py    # leitura de arquivos enviados
├── interface/
│   └── streamlit_app.py      # UI e adapter "driving" da aplicação
├── config.py            # configuração via variáveis de ambiente
└── container.py         # composition root (injeção de dependências)
```

- **LlamaIndex** cuida de chunking, embeddings e recuperação de contexto, persistindo os vetores no **Qdrant**.
- **LangChain** monta o prompt de RAG e conversa com o modelo de chat via **Ollama**.
- **Streamlit** é o único ponto que conhece `container.py`; toda a lógica de negócio vive em `domain/` e `application/`, testável sem UI, sem LLM e sem banco vetorial.

## Como rodar

```bash
cp .env.example .env
docker compose up --build
```

Isso sobe três serviços: `ollama` (modelo local), `qdrant` (banco vetorial) e `app` (Streamlit, em `http://localhost:8501`). Um serviço auxiliar `ollama-pull` baixa os modelos configurados antes da aplicação subir.

## Configuração

Variáveis de ambiente (ver `.env.example`):

| Variável             | Descrição                                   | Padrão                  |
| -------------------- | -------------------------------------------- | ------------------------ |
| `OLLAMA_BASE_URL`    | Endpoint do servidor Ollama                  | `http://ollama:11434`   |
| `OLLAMA_LLM_MODEL`   | Modelo usado para gerar respostas            | `llama3.2`               |
| `OLLAMA_EMBED_MODEL` | Modelo usado para gerar embeddings           | `nomic-embed-text`       |
| `QDRANT_URL`         | Endpoint do Qdrant                           | `http://qdrant:6333`    |
| `QDRANT_COLLECTION`  | Nome da coleção de vetores                   | `ragchat_documents`      |
| `CHUNK_SIZE`         | Tamanho dos chunks de texto                  | `512`                     |
| `CHUNK_OVERLAP`      | Sobreposição entre chunks                    | `64`                      |
| `TOP_K`              | Quantidade de chunks recuperados por pergunta | `4`                       |

## Desenvolvimento local

```bash
make install
make lint
make typecheck
make test
```

Os testes unitários cobrem `application/` usando fakes dos ports (`VectorIndex`, `ChatModel`), sem depender de Ollama, Qdrant ou Streamlit em execução.
