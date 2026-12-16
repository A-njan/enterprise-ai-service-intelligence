# Product Requirements

## Problem
IT support staff lose time searching manuals, old tickets and reports.

## Users
- **Support Agent:** asks questions, views tickets, starts investigations
- **Admin:** also manages documents and users

## Core features
| ID | Feature | Done when |
|---|---|---|
| R1 | Document ingestion | Documents are cleaned, split and stored with their source |
| R2 | Hybrid search | Compared with keyword-only and meaning-only search |
| R3 | Cited answers | Each answer links to the documents it used |
| R4 | Abstention | Tested on questions the documents cannot answer |
| R5 | Evaluation | Recall@K, MRR, nDCG and answer quality are reported |
| R6 | NL-to-SQL | Only validated, read-only queries can run |
| R7 | Agent workflow | One action needs human approval and is recorded |
| R8 | Login and roles | Permissions are checked in the backend |
| R9 | Website | All core features can be used in a browser |
| R10 | Deployment | Docker, automated tests and one online deployment |

## Only if time remains
MCP, multi-agent systems, Redis, Kubernetes, microservices, dashboards

## Known limits
- Public data only, no real company users
- TechQA covers IBM products only
