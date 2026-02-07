from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


# Chat schemas
class ChatMessage(BaseModel):
    """Single chat message."""
    role: str = Field(..., description="Message role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Chat request payload."""
    message: str = Field(..., description="User message")
    conversation_history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="Optional conversation history for context"
    )
    use_rag: Optional[bool] = Field(
        default=None,
        description="Force RAG usage (None = auto-detect)"
    )


class ChatResponse(BaseModel):
    """Chat response payload."""
    response: str = Field(..., description="Agent's response")
    tools_used: List[str] = Field(
        default_factory=list,
        description="Names of tools used (e.g., 'retrieve_knowledge', 'create_ticket')"
    )
    chat_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata (e.g., ticket_id, chunks_retrieved)"
    )


# Ingestion schemas
class IngestionResponse(BaseModel):
    """Document ingestion response."""
    total_files: int
    successful: int
    failed: int
    total_chunks: int
    results: List[Dict[str, Any]]
    message: str


# Health check schema
class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: datetime
    services: Dict[str, bool]
    version: str = "1.0.0"


# Error schema
class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)