# Enterprise AI Service Intelligence Platform

A RAG application for IT support teams, built on real public data.

**Status:** early development. The dataset audit is in progress.

## Setup (Windows)

    py -3.12 -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python scripts/download_techqa.py
    python scripts/inspect_techqa.py
