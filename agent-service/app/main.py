from fastapi import FastAPI
from contextlib import asynccontextmanager
import logging

from app.config import get_settings
from app.api.routes import router
from app.database.connection import initialize_database, close_database

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager for the FastAPI application.
    
    Handles startup and shutdown events.
    """
    # Startup
    logger.info("Starting AI Agent Service...")
    logger.info(f"Model: {settings.agent_model}")
    logger.info(f"Database: {settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}")
    logger.info(f"MCP Server: {settings.mcp_server_url}")
    
    # Initialize database
    try:
        initialize_database()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down AI Agent Service...")
    close_database()
    logger.info("Shutdown complete")


# Create FastAPI application
app = FastAPI(
    title="AI Agent Service",
    description="""
    Production-ready AI agent with RAG and ticket creation capabilities.
    
    Features:
    - Chat with an intelligent agent powered by PydanticAI
    - Retrieval-Augmented Generation (RAG) for internal knowledge
    - Ticket creation via MCP protocol
    - Document ingestion pipeline
    
    The agent automatically decides when to:
    - Use RAG to retrieve relevant documentation
    - Create tickets for user requests
    - Answer directly from its knowledge base
    """,
    version="1.0.0",
    lifespan=lifespan
)

# Include API routes
app.include_router(router, prefix="/api/v1")


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "AI Agent Service",
        "status": "running",
        "version": "1.0.0",
        "docs": "/docs",
        "api": "/api/v1"
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=settings.agent_service_port,
        reload=False,  # Set to True for development
        log_level="info"
    )