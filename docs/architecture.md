# Architecture

This is the planned design. It will change as we test and learn.

```mermaid
flowchart TD
    User --> Website
    Website --> API[Backend: FastAPI, login, roles]
    API --> RAG[RAG: cited answers]
    API --> SQL[NL-to-SQL: ticket questions]
    API --> Agent[Agent: human approval]
    Agent --> RAG
    Agent --> SQL
    RAG --> DB[(PostgreSQL)]
    SQL --> DB
    RAG --> LLM[AI model]
    SQL --> LLM
    Agent --> LLM
    Data[Documents and tickets] --> Pipeline[Data pipeline]
    Pipeline --> DB
```

## How a question is answered

```mermaid
flowchart LR
    Q[Question] --> K[Keyword search]
    Q --> M[Meaning search]
    K --> C[Combine and rerank]
    M --> C
    C --> E{Enough evidence?}
    E -->|Yes| A[Answer with sources]
    E -->|No| N[I do not know]
```

## Parts
| Part | Folder | Job |
|---|---|---|
| Data pipeline | src/ingestion | Clean, split and store documents |
| Search | src/retrieval | Find the best document parts |
| Answers | src/generation | Write answers with sources |
| Ticket analytics | src/analytics | Turn questions into safe SQL |
| Agent | src/agents | Investigate, then ask for approval |
| Backend | src/api | Receive requests, return results |
| Database | src/database | Store and read data |
| Security | src/security | Login, roles, audit records |

## Security rules
- Permissions are checked in the backend, not only on the website
- NL-to-SQL uses a read-only database user
- Retrieved text is treated as data, never as instructions
- Secrets stay in .env and are never committed
