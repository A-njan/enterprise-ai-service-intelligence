# Decisions

| Topic | Choice | Why | Status |
|---|---|---|---|
| Backend | FastAPI | Python-based, checks inputs, creates API docs | Agreed |
| Structure | One application | Simpler than microservices for one developer | Agreed |
| Database | PostgreSQL | Handles tickets, users and audit records | Agreed |
| Vector search | pgvector or Qdrant | Compare before choosing | Open |
| Embedding model | - | Compare on our test questions | Open |
| AI model | - | Compare quality, cost and speed | Open |
| Agent tool | LangGraph or plain Python | Compare in Phase 3 | Open |
| Website | - | Choose in Phase 3 | Open |
| Hosting | - | Choose in Phase 4 | Open |
