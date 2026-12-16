# Enterprise AI Service Intelligence Platform

A production-style RAG application for IT support teams, built on real public data.

**Status:** early development. The features below are planned, not finished.

## Planned features
- Answers to IT questions, with sources
- "I don't know" when the documents have no answer
- Plain-English questions about ticket data (NL-to-SQL)
- An agent that asks for human approval
- Login with two roles: Admin and Support Agent

## Documentation
- [Requirements](docs/product-requirements.md)
- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Datasets](docs/datasets.md)
- [Decisions](docs/architecture-decisions/decisions.md)
- [Project status](PROJECT_STATUS.md)

## Setup (Windows)

    py -3.12 -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python scripts/download_techqa.py
    python scripts/inspect_techqa.py
