# AI Agent System with RAG and MCP

Production-ready AI agent system built with **PydanticAI**, **FastAPI**, and **PostgreSQL with pgvector**. The agent intelligently decides when to retrieve internal knowledge (RAG), create tickets (via MCP), or answer directly.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         User                                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              Agent Service (FastAPI)                        │
│  ┌──────────────────────────────────────────────────────┐   │
│  │          PydanticAI Agent                            │   │
│  │  - Query Analysis                                    │   │
│  │  - Tool Selection (RAG / Ticket / Direct Answer)     │   │
│  │  - Response Generation                               │   │
│  └────┬───────────────────────────────────┬─────────────┘   │
│       │                                   │                 │
│       ▼                                   ▼                 │
│  ┌─────────────┐                   ┌──────────────┐         │
│  │ RAG Pipeline│                   │  MCP Client  │         │
│  │  - Chunking │                   │              │         │
│  │  - Embedding│                   └───────┬──────┘         │
│  │  - Retrieval│                           │                │
│  └──────┬──────┘                           │                │
└─────────┼──────────────────────────────────┼────────────────┘
          │                                  │
          ▼                                  ▼
┌──────────────────────┐         ┌──────────────────────┐
│  PostgreSQL+pgvector │◄────────┤   MCP Server         │
│  - Document Chunks   │         │   (FastMCP)          │
│  - Vector Embeddings │         │  - create_ticket     │
│  - Tickets           │         └──────────────────────┘
└──────────────────────┘
```

## Features

### 1. Intelligent Agent (PydanticAI)
- **Automatic tool selection**: Analyzes queries to decide when to use RAG, create tickets, or answer directly
- **Context-aware responses**: Maintains conversation history
- **Production-ready**: Built with type safety and structured outputs

### 2. Retrieval-Augmented Generation (RAG)
- **Document ingestion pipeline**:
  - Reads documents from `new-docs/` directory
  - Chunks documents intelligently (token-based with overlap)
  - Generates embeddings using OpenAI
  - Stores in PostgreSQL with pgvector
  - Moves processed files to `processed-docs/`
  
- **Similarity search**:
  - Cosine similarity using pgvector's optimized IVFFLAT index
  - Configurable top-K retrieval
  - Returns relevant chunks with similarity scores

### 3. Ticket Creation via MCP
- **MCP Server** (FastMCP):
  - Exposes `create_ticket` tool
  - Validates ticket data
  - Direct database access for ticket storage
  
- **Agent integration**:
  - Agent calls MCP tool when user requests ticket creation
  - Extracts ticket fields from natural language
  - Returns structured confirmation

### 4. FastAPI Application
- **RESTful endpoints**:
  - `POST /api/v1/chat` - Chat with agent
  - `POST /api/v1/ingest` - Ingest documents
  - `GET /api/v1/health` - Health check
  
- **Interactive documentation** at `/docs`

## Quick Start

### Prerequisites
- Docker and docker-compose
- OpenAI API key

### 1. Setup

```bash
# Clone/create the project
cd ai-agent-system

# Copy environment template
cp .env.example .env

# Edit .env and add your OpenAI API key
nano .env
```

### 2. Start Services

```bash
# Build and start all services
docker-compose up -d

# Check logs
docker-compose logs -f

# Verify services are healthy
curl http://localhost:8000/api/v1/health
```

### 3. Add Documents for RAG

```bash
# Add documents to index
cp your-policy-doc.txt new-docs/
cp technical-guide.md new-docs/

# Trigger ingestion
curl -X POST http://localhost:8000/api/v1/ingest

# Documents will be moved to processed-docs/ after successful indexing
```

### 4. Chat with the Agent

```bash
# Simple chat
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is our vacation policy?"
  }'

# Create a ticket
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Create a high priority technical ticket: Database connection timeout on production server"
  }'

# With conversation history
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Tell me more about that",
    "conversation_history": [
      {"role": "user", "content": "What is our vacation policy?"},
      {"role": "assistant", "content": "According to our policy..."}
    ]
  }'
```

## Agent Decision Logic

The agent automatically determines which approach to use:

### Use RAG (retrieve_knowledge tool)
- Queries about company policies, procedures, documentation
- Keywords: "our policy", "according to docs", "internal guide"
- When specific technical details might be documented

### Create Ticket (create_ticket tool)
- User explicitly requests ticket creation
- Issue reporting that should be tracked
- Keywords: "create ticket", "log this issue", "submit request"

### Direct Answer
- General knowledge questions
- Conversational queries
- Questions agent can answer confidently

## Configuration

Edit `.env` to configure:

```bash
# Database
POSTGRES_DB=ai_agent_db
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_secure_password

# OpenAI
OPENAI_API_KEY=aa-...

# RAG Settings
CHUNK_SIZE=500              # Tokens per chunk
CHUNK_OVERLAP=50           # Overlap between chunks
TOP_K_RESULTS=5            # Number of chunks to retrieve

# Agent Settings
AGENT_MODEL=gpt-4o-mini    # or gpt-4o for better performance
TEMPERATURE=0.7
```

## Database Schema

### document_chunks
Stores document chunks with vector embeddings for RAG:
```sql
- id: SERIAL PRIMARY KEY
- document_name: VARCHAR(500)
- chunk_index: INTEGER
- content: TEXT
- embedding: vector(1536)  -- pgvector type
- metadata: JSONB
- created_at: TIMESTAMP
```

### tickets
Stores created tickets:
```sql
- id: SERIAL PRIMARY KEY
- title: VARCHAR(500)
- description: TEXT
- category: VARCHAR(100)  -- technical, operational, support, other
- priority: VARCHAR(50)   -- low, medium, high, critical
- status: VARCHAR(50)     -- open, in_progress, resolved, closed
- metadata: JSONB
- created_at: TIMESTAMP
- updated_at: TIMESTAMP
```

## API Reference

### POST /api/v1/chat

Chat with the AI agent.

**Request:**
```json
{
  "message": "What is our remote work policy?",
  "conversation_history": [
    {"role": "user", "content": "Previous message"},
    {"role": "assistant", "content": "Previous response"}
  ],
  "use_rag": null  // Optional: force RAG usage (true/false/null for auto)
}
```

**Response:**
```json
{
  "response": "According to our remote work policy...",
  "tools_used": ["retrieve_knowledge"],
  "metadata": {
    "chunks_retrieved": 3,
    "top_similarity": 0.89
  }
}
```

### POST /api/v1/ingest

Ingest documents from `new-docs/` directory.

**Response:**
```json
{
  "total_files": 5,
  "successful": 5,
  "failed": 0,
  "total_chunks": 42,
  "results": [...],
  "message": "Processed 5 of 5 files. Created 42 chunks."
}
```

### GET /api/v1/health

Health check for all services.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-02-07T10:30:00",
  "services": {
    "database": true,
    "mcp_server": true
  },
  "version": "1.0.0"
}
```

## Development

### Running Tests
```bash
# TODO: Add pytest tests
pytest
```

### Viewing Logs
```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f agent-service
docker-compose logs -f mcp-server
```

### Rebuilding After Changes
```bash
docker-compose down
docker-compose build
docker-compose up -d
```

## Production Considerations

1. **Security**:
   - Use strong database passwords
   - Protect OpenAI API key
   - Enable HTTPS/TLS
   - Implement rate limiting
   - Add authentication/authorization

2. **Scalability**:
   - Increase pgvector index lists for larger document sets
   - Use connection pooling (already configured)
   - Consider read replicas for heavy RAG workloads
   - Add caching layer for frequent queries

3. **Monitoring**:
   - Add structured logging
   - Implement metrics (Prometheus)
   - Set up alerting
   - Track agent tool usage patterns

4. **Cost Optimization**:
   - Use `gpt-4o-mini` for most queries
   - Batch embedding generation
   - Cache embeddings
   - Monitor OpenAI API usage

## Troubleshooting

### Agent not retrieving documents
1. Check if documents are ingested: `curl localhost:8000/api/v1/health`
2. Verify embeddings exist: `docker exec -it ai-agent-postgres psql -U postgres -d ai_agent_db -c "SELECT COUNT(*) FROM document_chunks;"`
3. Check query similarity scores in logs

### Ticket creation failing
1. Verify MCP server is running: `curl localhost:8001/health`
2. Check MCP server logs: `docker-compose logs mcp-server`
3. Verify database connectivity

### Container fails to start
1. Check logs: `docker-compose logs <service-name>`
2. Verify environment variables in `.env`
3. Ensure OpenAI API key is valid

## License

MIT

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request