# RAG Memory System

A production-ready **Retrieval-Augmented Generation (RAG)** system with **advanced memory management** built with Python, FastAPI, PostgreSQL (Supabase), and OpenAI.

This system enables AI assistants to maintain long-term memory across conversations, extract and remember user facts, perform semantic search over conversation history, and integrate external knowledge bases.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-blue.svg)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4-orange.svg)
![LangFuse](https://img.shields.io/badge/LangFuse-Observability-purple.svg)

## Features

### Memory Management
- **Semantic Search**: Find relevant past conversations using vector similarity (pgvector)
- **Cross-Session Memory**: Remember context across different chat sessions
- **Entity Extraction**: Automatically extract and store user facts (preferences, personal info, etc.)
- **Conversation Summarization**: Compress old conversations to save context window
- **Hybrid Search**: Combine vector similarity + keyword search for best results

### RAG Capabilities
- **Document Ingestion**: Chunk and embed documents for retrieval
- **Knowledge Base Search**: Retrieve relevant documents to augment responses
- **Configurable Chunking**: Control chunk size and overlap

### Observability
- **LangFuse Integration**: Track all LLM calls, token usage, and costs
- **Debug Mode**: See memory retrieval details in real-time

### API & CLI
- **FastAPI REST API**: Production-ready endpoints with Swagger docs
- **Command-Line Chat**: Interactive CLI for testing and development

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Query                               │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FastAPI / CLI Interface                       │
│                   (api/main.py, chat.py)                        │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                        RAG Chain                                 │
│                     (rag/chain.py)                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │   Memory    │  │  Document   │  │    Entity Extraction    │  │
│  │  Retrieval  │  │  Retrieval  │  │   (User Facts)          │  │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      LLM Client                                  │
│                    (llm/client.py)                              │
│              OpenAI GPT-4 + LangFuse Tracing                    │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   PostgreSQL (Supabase)                         │
│                      with pgvector                              │
│  ┌──────────┐  ┌────────────┐  ┌──────────┐  ┌───────────────┐ │
│  │ messages │  │ summaries  │  │ entities │  │   documents   │ │
│  │(+vector) │  │ (+vector)  │  │          │  │   (+vector)   │ │
│  └──────────┘  └────────────┘  └──────────┘  └───────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| **Language** | Python 3.10+ |
| **Web Framework** | FastAPI |
| **Database** | PostgreSQL (Supabase) |
| **Vector Search** | pgvector |
| **LLM** | OpenAI GPT-4 |
| **Embeddings** | OpenAI text-embedding-ada-002 |
| **Observability** | LangFuse |
| **Package Manager** | uv |

## Project Structure

```
memory_management/
├── api/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   └── chat_routes.py       # Chat API endpoints
├── config/
│   ├── __init__.py
│   └── settings.py          # Pydantic settings management
├── database/
│   ├── __init__.py
│   ├── connection.py        # Database connection manager
│   └── schema.sql           # PostgreSQL schema with pgvector
├── llm/
│   ├── __init__.py
│   ├── client.py            # OpenAI client with LangFuse tracing
│   └── prompts.py           # Prompt templates
├── memory/
│   ├── __init__.py
│   ├── storage.py           # Save messages with embeddings
│   ├── retrieval.py         # Semantic & hybrid search
│   ├── summarization.py     # Conversation compression
│   └── entity_extraction.py # Extract user facts
├── observability/
│   ├── __init__.py
│   └── langfuse_config.py   # LangFuse integration
├── rag/
│   ├── __init__.py
│   ├── chain.py             # Main RAG chain
│   ├── retriever.py         # Document retrieval
│   └── document_processor.py# Document chunking & ingestion
├── tests/
│   ├── __init__.py
│   └── test_rag_quality.py  # Test suite
├── utils/
│   ├── __init__.py
│   └── embeddings.py        # Embedding generation
├── .env.example             # Environment variables template
├── chat.py                  # CLI chat interface
├── test_setup.py            # Setup verification script
├── requirements.txt         # Dependencies (pip)
└── pyproject.toml           # Dependencies (uv)
```

## Quick Start

### Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- Supabase account (free tier works)
- OpenAI API key
- LangFuse account (free tier works)

### 1. Clone the Repository

```bash
git clone https://github.com/abdullahhunjra/intelligent-memory-rag-engine.git
cd intelligent-memory-rag-engine
```

### 2. Set Up Environment Variables

```bash
cp .env.example .env
```

Edit `.env` with your API keys:

```env
# Supabase - https://supabase.com/dashboard/project/YOUR_PROJECT/settings/database
DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@db.YOUR_PROJECT.supabase.co:5432/postgres

# OpenAI - https://platform.openai.com/api-keys
OPENAI_API_KEY=sk-your-openai-key

# LangFuse - https://cloud.langfuse.com (Settings > API Keys)
LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key
```


### 3. Set Up Database

1. Go to your Supabase project dashboard
2. Navigate to **SQL Editor**
3. Paste the contents of `database/schema.sql`
4. Click **Run**

### 4. Install Dependencies

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

### 5. Verify Setup

```bash
uv run python test_setup.py
```

You should see all checks pass:
```
[PASS] DATABASE_URL
[PASS] OPENAI_API_KEY
[PASS] pgvector extension
[PASS] Table: messages
...
All checks passed! Your system is ready to use.
```

### 6. Start Chatting

**Command Line (Recommended for testing):**
```bash
uv run python chat.py --user your_name --debug
```

**REST API:**
```bash
uv run uvicorn api.main:app --reload
# Open http://localhost:8000/docs
```

## Usage

### CLI Chat

```bash
# Basic chat
uv run python chat.py

# With user ID (for persistent memory)
uv run python chat.py --user abdullah

# Debug mode (see memory retrieval details)
uv run python chat.py --debug

# Simple mode (memory only, no RAG)
uv run python chat.py --simple
```

**In-chat commands:**

| Command | Description |
|---------|-------------|
| `/quit` | Exit the chat |
| `/new` | Start a new session |
| `/history` | Show conversation history |
| `/facts` | Show known facts about you |
| `/sessions` | Show past sessions |
| `/debug` | Toggle debug mode |
| `/help` | Show help |

**Example Session:**
```
============================================================
  RAG MEMORY SYSTEM - Chat Interface
============================================================
  User ID: abdullah
  Session: a1b2c3d4...
  Mode: RAG + Memory
  Debug: ON

You: Hi, my name is Abdullah and I'm a software engineer

  [DEBUG] Memory Retrieval:
    - Recent messages (this session): 0
    - Semantic search results: 0
    - Total messages in DB: 0

AI: Hello Abdullah! Nice to meet you. It's great to connect with a
    fellow software engineer. What kind of projects are you working on?

You: What's my name?

  [DEBUG] Memory Retrieval:
    - Recent messages (this session): 2
    - Semantic search results: 1
      [1] similarity=0.87: Hi, my name is Abdullah and I'm a software...
    - Total messages in DB: 2

AI: Your name is Abdullah! You mentioned that when we first started
    chatting. You also told me you're a software engineer.
```

### REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat/` | Main chat with RAG + memory |
| `POST` | `/chat/simple` | Simple chat (memory only) |
| `GET` | `/chat/history/{session_id}` | Get conversation history |
| `GET` | `/chat/sessions/{user_id}` | Get user's sessions |
| `GET` | `/chat/entities/{user_id}` | Get extracted user facts |
| `GET` | `/health` | Health check |

**Example API Request:**
```bash
curl -X POST http://localhost:8000/chat/ \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Hello, my name is Abdullah and I love Python",
    "user_id": "abdullah",
    "use_memory": true,
    "use_rag": true
  }'
```

**Response:**
```json
{
  "answer": "Hello Abdullah! It's great to meet a Python enthusiast...",
  "session_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "sources": {
    "documents": [],
    "memory_used": true,
    "rag_used": true
  }
}
```

## How Memory Works

### 1. Message Storage
Every message is stored with its embedding vector:
```
User says: "I'm a software engineer in San Francisco"
         ↓
    [Generate Embedding via OpenAI]
         ↓
    Store in PostgreSQL with 1536-dim vector
```

### 2. Semantic Search
When you ask a question, the system searches for relevant past conversations:
```
New query: "What do I do for work?"
         ↓
    [Generate Query Embedding]
         ↓
    [Vector Similarity Search via pgvector]
         ↓
    Found: "I'm a software engineer" (similarity: 0.89)
```

### 3. Entity Extraction
The system automatically extracts facts about you using GPT-4:
```
You: "I love pizza and I live in Boston"
         ↓
    [LLM Extraction]
         ↓
    Stored entities:
      - preference: favorite_food = "pizza"
      - location: city = "Boston"
```

### 4. Context Building
For each response, the system combines:
- **Recent messages** from current session (last 10)
- **Semantic search results** from all past conversations (top 5)
- **Known user facts** extracted over time
- **Retrieved documents** from knowledge base (if RAG enabled)

## Configuration

All settings can be configured via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MEMORY_RETRIEVAL_LIMIT` | 5 | Max semantic search results |
| `SIMILARITY_THRESHOLD` | 0.7 | Min similarity score (0-1) |
| `MEMORY_WINDOW_SIZE` | 10 | Recent messages to include |
| `ENABLE_SUMMARIZATION` | true | Auto-summarize old conversations |
| `SUMMARIZE_AFTER_DAYS` | 7 | Summarize conversations older than N days |
| `RAG_RETRIEVAL_K` | 3 | Documents to retrieve |
| `CHUNK_SIZE` | 500 | Document chunk size |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks |
| `CHAT_MODEL` | gpt-4 | OpenAI model for chat |
| `EMBEDDING_MODEL` | text-embedding-ada-002 | Model for embeddings |

## Observability with LangFuse

All LLM calls are automatically traced to LangFuse:

1. Go to https://cloud.langfuse.com
2. Open your project
3. View **Traces** to see:
   - Input/output for each LLM call
   - Token usage and costs
   - Latency metrics
   - Error tracking

## Database Schema

### Tables

**messages** - Conversation history with embeddings
```sql
CREATE TABLE messages (
    id BIGSERIAL PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    session_id VARCHAR(255) NOT NULL,
    role VARCHAR(20) CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    embedding VECTOR(1536),
    metadata JSONB DEFAULT '{}',
    timestamp TIMESTAMP DEFAULT NOW()
);
```

**conversation_summaries** - Compressed old conversations
```sql
CREATE TABLE conversation_summaries (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    session_id VARCHAR(255) NOT NULL UNIQUE,
    summary TEXT NOT NULL,
    summary_embedding VECTOR(1536),
    topics TEXT[],
    key_entities TEXT[],
    message_count INTEGER,
    start_time TIMESTAMP,
    end_time TIMESTAMP
);
```

**extracted_entities** - User facts
```sql
CREATE TABLE extracted_entities (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    entity_type VARCHAR(100),
    entity_name VARCHAR(255) NOT NULL,
    entity_value TEXT NOT NULL,
    confidence FLOAT,
    mention_count INTEGER DEFAULT 1,
    first_mentioned TIMESTAMP,
    last_mentioned TIMESTAMP,
    UNIQUE (user_id, entity_name)
);
```

**documents** - RAG knowledge base
```sql
CREATE TABLE documents (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding VECTOR(1536),
    metadata JSONB DEFAULT '{}',
    source VARCHAR(255),
    chunk_index INTEGER
);
```

## Testing

```bash
# Run setup verification
uv run python test_setup.py

# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=.

# Run specific test
uv run pytest tests/test_rag_quality.py -v
```

## Future Improvements

- [ ] Add Redis caching for embeddings
- [ ] Implement async database operations with connection pooling
- [ ] Support multiple embedding models (Cohere, Voyage AI)
- [ ] Add reranking with cross-encoders
- [ ] Implement streaming responses in CLI
- [ ] Add conversation branching
- [ ] Support multi-modal inputs (images)
- [ ] Add batch summarization background job

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙋‍♂️ Author

**Abdullah Shahzad**  
📧 [abdullahhunjra@gmail.com](mailto:abdullahshahzadhunjra@gmail.com)  
🔗 [LinkedIn](https://www.linkedin.com/in/abdullahhunjra)  
💻 [GitHub](https://github.com/abdullahhunjra)


---

Built with OpenAI, PostgreSQL (Supabase), pgvector, and LangFuse
