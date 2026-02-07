from fastapi import APIRouter, HTTPException, BackgroundTasks
from datetime import datetime
import logging
from sqlalchemy import text
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    IngestionResponse,
    HealthResponse,
    ErrorResponse
)
from app.agent.core import agent
from app.agent.dependencies import create_agent_dependencies
from app.rag.ingestion import DocumentIngestionPipeline

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Chat with the AI agent.
    
    The agent will:
    1. Analyze the query
    2. Decide whether to use RAG, create tickets, or answer directly
    3. Return a response with metadata about tools used
    """
    logger.info(f"Chat request: {request.message[:100]}...")
    
    try:
        # Create agent dependencies
        deps = create_agent_dependencies()
        
        # Prepare conversation history if provided
        messages = []
        if request.conversation_history:
            for msg in request.conversation_history:
                messages.append({
                    'role': msg.role,
                    'content': msg.content
                })
        
        # Run agent
        result = await agent.run(
            request.message,
            deps=deps,
            message_history=messages if messages else None
        )

        # Extract response and metadata
        output = result.output
        if output is None:
            response_text = ""
        elif isinstance(output, str):
            response_text = output
        else:
            response_text = output.model_dump_json()
        
        # Determine which tools were used
        tools_used = []
        chat_metadata = {}

        # Check if tools were called
        for msg in result.all_messages():
            if hasattr(msg, "parts"):
                for part in msg.parts:
                    if hasattr(part, "tool_name"):
                        tool_name = part.tool_name
                        if tool_name not in tools_used:
                            tools_used.append(tool_name)

                        if hasattr(part, "tool_return"):
                            if tool_name == "retrieve_knowledge":
                                chat_metadata["chunks_retrieved"] = getattr(
                                    part.tool_return, "num_chunks", 0
                                )
                                chat_metadata["top_similarity"] = getattr(
                                    part.tool_return, "top_similarity", 0.0
                                )
                            elif tool_name == "create_ticket":
                                chat_metadata["ticket_id"] = getattr(
                                    part.tool_return, "ticket_id", None
                                )
                                chat_metadata["ticket_status"] = getattr(
                                    part.tool_return, "status", None
                                )
                
        logger.info(f"Chat response generated, tools used: {tools_used}")
        
        return ChatResponse(
            response=str(response_text),
            tools_used=tools_used,
            chat_metadata=chat_metadata
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process chat request: {str(e)}"
        )


@router.post("/ingest", response_model=IngestionResponse)
async def ingest_documents(background_tasks: BackgroundTasks) -> IngestionResponse:
    """
    Ingest all documents from new-docs/ directory.
    
    This endpoint:
    1. Reads files from new-docs/
    2. Chunks each document
    3. Generates embeddings
    4. Stores in PostgreSQL with pgvector
    5. Moves processed files to processed-docs/
    
    The process runs synchronously to provide immediate feedback.
    For large batches, consider using background_tasks for async processing.
    """
    logger.info("Document ingestion requested")
    
    try:
        pipeline = DocumentIngestionPipeline()
        result = pipeline.ingest_all()
        
        message = (
            f"Processed {result['successful']} of {result['total_files']} files. "
            f"Created {result['total_chunks']} chunks."
        )
        
        if result['failed'] > 0:
            message += f" {result['failed']} files failed."
        
        logger.info(f"Ingestion complete: {message}")
        
        return IngestionResponse(
            total_files=result['total_files'],
            successful=result['successful'],
            failed=result['failed'],
            total_chunks=result['total_chunks'],
            results=result['results'],
            message=message
        )
        
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to ingest documents: {str(e)}"
        )


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.
    
    Checks connectivity to:
    - Database
    - MCP server
    """
    logger.debug("Health check requested")
    
    services = {
        "database": False,
        "mcp_server": False
    }
    
    # Check database
    try:
        from app.database.connection import get_db_session
        with get_db_session() as session:
            session.execute(text("SELECT 1"))
        services["database"] = True
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
    
    
    overall_status = "healthy" if all(services.values()) else "degraded"
    
    return HealthResponse(
        status=overall_status,
        timestamp=datetime.utcnow(),
        services=services
    )


@router.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "service": "AI Agent Service",
        "version": "1.0.0",
        "endpoints": {
            "chat": "POST /chat - Chat with the AI agent",
            "ingest": "POST /ingest - Ingest documents for RAG",
            "health": "GET /health - Health check"
        },
        "documentation": "/docs"
    }