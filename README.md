# Baymax (FinSolve)
### Enterprise Role-Based AI Assistant using Retrieval-Augmented Generation (RAG)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![React](https://img.shields.io/badge/React-Frontend-61DAFB)
![Vite](https://img.shields.io/badge/Vite-Build-purple)
![Render](https://img.shields.io/badge/Render-Deployment-46E3B7)
![Neon](https://img.shields.io/badge/Neon-PostgreSQL-00E599)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector_DB-000000)
![Groq](https://img.shields.io/badge/Groq-Qwen_3.8_27B-F55036)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Overview

Baymax (FinSolve) is a secure enterprise AI assistant that allows employees to query internal company documents using a Large Language Model while ensuring they only receive information they are authorized to access.

Unlike a traditional chatbot, Baymax (FinSolve) performs **authentication**, **role-based authorization**, and **document retrieval** before generating an AI response. Every answer is produced only from documents that belong to the authenticated user's role.

The project demonstrates how modern AI applications can combine secure authentication, Retrieval-Augmented Generation (RAG), and cloud deployment into a single production-ready system.

---

## Why We Built This Project

Many AI chatbots can answer questions, but very few demonstrate how AI systems should operate inside an enterprise environment where document security is critical.

Baymax (FinSolve) was built to explore questions such as:

- How can employees securely interact with company documents?
- How can AI respect department-level permissions?
- How can authentication and authorization remain independent?
- How can a complete AI application be deployed securely on the cloud?

The project focuses on solving these problems while following clean software engineering principles and modular architecture.

---

## Key Features

### Authentication & Security

- JWT-based authentication
- Refresh token rotation
- HttpOnly cookie authentication
- Automatic access token refresh
- Absolute session expiry
- Session binding
- Salted bcrypt password hashing (raw `bcrypt`)
- Progressive account lockout (exponential backoff)
- Secure logout with session invalidation

---

### Role-Based Access Control (RBAC)

Each employee belongs to exactly one application role.

Supported roles include:

- Finance
- Human Resources
- Engineering
- Marketing
- Employee
- C-Level
- Administrator

Every AI request is authorized before document retrieval begins, ensuring users can only access information permitted for their department.

---

### Retrieval-Augmented Generation (RAG)

Baymax (FinSolve) implements a complete Retrieval-Augmented Generation pipeline.

The workflow includes:

- Document ingestion (offline via `seed_pinecone.py`)
- Automatic text chunking (`chunk_size=2000`, `chunk_overlap=200`)
- FastEmbed local ONNX embeddings (`BAAI/bge-small-en-v1.5`, 384 dims)
- Pinecone Serverless vector storage (isolated namespace per role)
- Semantic retrieval using MMR (`fetch_k=30`, `k=10`)
- Prompt construction with period metadata headers
- AI response generation using Groq `qwen/qwen3.8-27b` (configurable via `GROQ_MODEL`)

Only authorized documents participate in retrieval.

---

## 📸 Project Screenshots

### 🏠 Home Page

<img src="screenshots/image1.png" width="900"/>

A modern landing page introducing Baymax (FinSolve), its core capabilities, platform features, interactive demo guide, and public dataset for visitors to explore without authentication.

---

### 🔐 Secure Login

<img src="screenshots/image7.png" width="900"/>

JWT-based authentication using HttpOnly cookies with secure session management and refresh token support.

---

### 📊 Dashboard

<img src="screenshots/image8.png" width="900"/>

Displays authenticated user information, assigned role, and quick access to AI chat, dataset viewer, and password management.

---

### 🤖 AI Chat (RAG)
 
<img src="screenshots/image10.png" width="900"/>   

Enterprise Retrieval-Augmented Generation (RAG) interface that answers questions exclusively from authorized company documents while enforcing Role-Based Access Control.

---

### 📜 Example Questions

<img src="screenshots/image9.png" width="900"/>

Built-in example prompts help users quickly explore the knowledge base without needing to invent their own queries.

---

### 📚 Public Dataset Viewer

<img src="screenshots/image11.png" width="900"/>

Browse the complete company dataset without authentication and open individual documents through an interactive document viewer.

---

### 💡 Interactive Knowledge Cards

<img src="screenshots/image4.png" width="900"/>

Clickable cards showcasing interesting facts about the platform while demonstrating interactive frontend components.

---

### 👨‍💻 Meet the Builders

<img src="screenshots/image12.png" width="900"/>
<img src="screenshots/image.png" width="900"/>

Introduces the developers behind Baymax (FinSolve) with a polished team section and project credits.

---

### Frontend

The frontend is built with React and focuses on simplicity, modularity, and secure communication with the backend.

Implemented features include:

- Secure login
- Protected routes
- Dashboard
- AI chat interface
- Public dataset browser
- RBAC-protected dataset viewer
- Change password
- First-time password setup
- Admin user creation
- Automatic session handling

---

### Backend

The FastAPI backend manages:

- Authentication
- Authorization
- Session management
- PostgreSQL integration
- Document retrieval
- AI pipeline
- Administration endpoints
- Secure cookie handling

Business logic is organized into modular components to improve readability and maintainability.

---

## Cloud Deployment

Baymax (FinSolve) is deployed on **Render** using the blueprint in `render.yaml`.

Production infrastructure includes:

- Render Static Site (React + Vite) with `/api/*` rewrite proxy
- Render Web Service (FastAPI + Uvicorn, Python 3.11.9)
- Neon Serverless PostgreSQL (`psycopg2` `SimpleConnectionPool(5, 20)`)
- Pinecone Serverless (`company-docs`, 384-dim Cosine, role namespaces)
- Groq API (`qwen/qwen3.8-27b`, configurable via `GROQ_MODEL`)
- UptimeRobot pinging `GET /keep-alive` to prevent free-tier sleep

The application is accessible securely over HTTPS:
- Frontend: `https://finsolve-frontend-wj4o.onrender.com`
- Backend: `https://finsolve-backend.onrender.com`

---

## Technology Stack

| Category | Technologies |
|----------|--------------|
| **Frontend** | React 19, Vite, React Router, Axios, Context API |
| **Backend** | FastAPI, Uvicorn, Python 3.11.9 |
| **Authentication** | HS256 JWT (15m), SHA-256 Rotated Refresh Tokens (7d), HttpOnly Cookies, Raw bcrypt |
| **Database** | Neon PostgreSQL (`psycopg2` Connection Pool) |
| **AI** | Groq API (`qwen/qwen3.8-27b`, env: `GROQ_MODEL`) |
| **Embeddings** | FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX, 384d) |
| **Vector Database** | Pinecone Serverless (`company-docs`, role namespaces) |
| **Deployment** | Render (Blueprint `render.yaml`), UptimeRobot (`/keep-alive`) |
| **Version Control** | Git, GitHub |

---

## High-Level Architecture

```
User Browser
    │
    ▼
HTTPS → Render Static Site (React + Vite)
    │    ├── /*      → /index.html (SPA routing)
    │    └── /api/*  → Render Backend Proxy
    ▼
FastAPI Backend (Python 3.11.9)
    ├── Auth & Session (bcrypt, HS256 JWT, FOR UPDATE rotation)
    ├── Document Service (public /dataset & RBAC /documents)
    ├── Neon PostgreSQL (users table, SimpleConnectionPool 5–20)
    └── RAG Engine (2-layer RBAC + FastEmbed singleton)
            │
            ▼
        Pinecone Serverless (role namespaces, MMR k=10)
            │
            ▼
        Groq API (qwen/qwen3.8-27b, temp=0.2)
            │
            ▼
        Grounded Answer + Sources

UptimeRobot ──► GET /keep-alive ──► Neon (SELECT 1) + Pinecone (stats)
```

---

## Project Highlights

- Production-ready deployment on Render
- Secure enterprise authentication (raw bcrypt, rotating refresh tokens)
- Role-Based Access Control (RBAC) with isolated Pinecone namespaces
- Retrieval-Augmented Generation (RAG) with MMR and period metadata headers
- Neon PostgreSQL with connection pooling and `FOR UPDATE` row locking
- Automated `/keep-alive` endpoint + UptimeRobot integration
- Modular FastAPI backend & React frontend with single-flight token refresh
- End-to-end manual testing (`docs/MANUAL_TESTING.md`)

---



## Project Structure

```
Role-Based-AI-Assistant/

├── backend/
│   ├── auth/
│   ├── document_service/
│   ├── rag_engine/
│   ├── main.py
│   └── shared_cons.py
│
├── frontend/
│   ├── src/
│   └── public/
│
├── data/
├── docs/
├── scripts/
├── init_db.py
├── seed_pinecone.py
├── render.yaml
├── requirements.txt
└── README.md
```

A detailed explanation of the project structure is available in:

```
docs/FOLDER_STRUCTURE.md
```

---

## Running the Project Locally

### Clone the repository

```bash
git clone https://github.com/<your-username>/Role-Based-AI-Assistant.git

cd Role-Based-AI-Assistant
```

---

### Backend Setup

Create a virtual environment

```bash
python -m venv venv
```

Activate it

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Configure your backend environment variables.

Example:

```env
DATABASE_URL=...
SECRET_KEY=...
GROQ_API_KEY=...
GROQ_MODEL=qwen/qwen3.8-27b
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=company-docs
CLIENT_URL=http://localhost:5173
```

Initialize the database (safe by default; only drops/resets `users` if `RESET_DB=true`):

```bash
python init_db.py
```

Seed the Pinecone index (run once after creating the `company-docs` 384-dim Cosine index):

```bash
python seed_pinecone.py
```

Run the backend

```bash
uvicorn backend.main:app --reload
```

---

### Frontend Setup

Navigate to the frontend

```bash
cd frontend
```

Install dependencies

```bash
npm install
```

Create your frontend environment file.

Example:

```env
VITE_API_URL=http://localhost:8000
```

Run the frontend

```bash
npm run dev
```

The application will now be available locally.

---

## Deployment

Baymax (FinSolve) is deployed on Render using `render.yaml`.

### Backend
- Render Web Service (Python 3.11.9, FastAPI + Uvicorn)
- Start command: `python init_db.py && uvicorn backend.main:app --host 0.0.0.0 --port $PORT`

### Frontend
- Production build generated using Vite
- Served as a Render Static Site with `/api/*` rewrite to the backend

### Database & AI
- Neon PostgreSQL (users, lockouts, sessions)
- Pinecone Serverless (`company-docs`, role namespaces)
- FastEmbed (`BAAI/bge-small-en-v1.5`) + Groq API (`qwen/qwen3.8-27b`)

### Security & Uptime
- HTTPS (managed by Render)
- HttpOnly, Secure, SameSite=None cookies
- UptimeRobot hitting `GET /keep-alive`

---

## Documentation

Comprehensive documentation is available inside the **docs/** directory.

| Document | Description |
|----------|-------------|
| PROJECT_CONTEXT.md | High-level overview of the project |
| SYSTEM_ARCHITECTURE.md | Complete system architecture |
| AUTH_FLOW.md | Authentication and session management |
| API_REFERENCE.md | Backend API documentation |
| DEPLOYMENT.md | Deployment guide |
| FOLDER_STRUCTURE.md | Repository organization |
| FRONTEND_STATUS.md | Frontend implementation details |
| MANUAL_TESTING.md | End-to-end testing report |
| FUTURE_WORK.md | Planned improvements for future versions |

---

## Future Roadmap

Version 1 focuses on delivering a complete, production-ready enterprise AI assistant.

Planned improvements for Version 2 include:

- Redis integration
- API rate limiting
- Docker Compose
- CI/CD using GitHub Actions
- Improved monitoring and logging
- Streaming AI responses
- Performance optimizations
- Enhanced administration features

A detailed roadmap is available in:

```
docs/FUTURE_WORK.md
```

---

## Design Principles

-Security-first authentication
-Separation of authentication and authorization
-Modular architecture
-Centralized API communication
-Least-privilege RBAC
-Maintainability and scalability

---

## Current Status

Current Version

```
v1.0
```

Status

```
Production Ready
```

Completed

- Secure authentication system
- Role-based authorization
- Enterprise RAG pipeline
- React frontend
- FastAPI backend
- Cloud deployment
- HTTPS configuration
- End-to-end manual testing
- Project documentation

Future work will focus on scalability, performance, and production enhancements while preserving the current architecture.

---

## Contributing

This repository currently serves as a personal portfolio and learning project.

Suggestions, bug reports, and constructive feedback are always welcome.

---

## Author

**Siddharth Jain**
**Nishant Bisht**

Computer Science Engineering Students

Graphic Era Deemed to be University

GitHub:

```
https://github.com/siddhistan
```

LinkedIn:

```
https://www.linkedin.com/in/siddharth-jain-494066382 
```

---

## Acknowledgements

This project was built using several outstanding open-source technologies.

Special thanks to the communities behind:

- FastAPI
- React
- Vite
- Docker
- PostgreSQL
- Neon PostgreSQL
- Pinecone
- FastEmbed
- LangChain
- Groq
- Render
- UptimeRobot

Their tools and documentation made this project possible.

---

If you found this project interesting, consider giving it a ⭐ on GitHub.
