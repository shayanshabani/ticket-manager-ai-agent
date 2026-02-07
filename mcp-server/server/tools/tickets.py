from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from datetime import datetime
import logging
from psycopg2.extras import Json
from server.database.connection import get_db_cursor

logger = logging.getLogger(__name__)


class TicketCreate(BaseModel):
    """Schema for ticket creation request."""
    title: str = Field(..., description="Ticket title (max 500 characters)")
    description: str = Field(..., description="Detailed ticket description")
    category: str = Field(..., description="Ticket category: technical, operational, support, or other")
    priority: str = Field(..., description="Ticket priority: low, medium, high, or critical")
    ticket_metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional metadata as JSON")


class TicketResponse(BaseModel):
    """Schema for ticket creation response."""
    id: int
    status: str
    created_at: datetime
    error_message: Optional[str] = None


def create_ticket(
    title: str,
    description: str,
    category: str,
    priority: str,
    ticket_metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Create a new ticket in the database.
    
    This is the MCP tool that the agent will call to create tickets.
    It validates input, inserts the ticket, and returns the result.
    
    Args:
        title: Ticket title
        description: Ticket description
        category: One of: technical, operational, support, other
        priority: One of: low, medium, high, critical
        ticket_metadata: Optional additional metadata
        
    Returns:
        Dictionary with id, status, created_at, and optional error_message
    """
    logger.info(f"Creating ticket: {title} (category={category}, priority={priority})")
    
    # Validate input using Pydantic
    try:
        ticket_data = TicketCreate(
            title=title,
            description=description,
            category=category.lower(),
            priority=priority.lower(),
            ticket_metadata=ticket_metadata or {}
        )
    except Exception as e:
        error_msg = f"Invalid ticket data: {str(e)}"
        logger.error(error_msg)
        return {
            "id": -1,
            "status": "error",
            "created_at": datetime.utcnow().isoformat(),
            "error_message": error_msg
        }
    
    # Insert ticket into database
    try:
        with get_db_cursor(commit=True) as cursor:
            cursor.execute(
                """
                INSERT INTO tickets (title, description, category, priority, ticket_metadata)
                VALUES (%(title)s, %(description)s, %(category)s, %(priority)s, %(ticket_metadata)s)
                RETURNING id, status, created_at
                """,
                {
                    "title": ticket_data.title,
                    "description": ticket_data.description,
                    "category": ticket_data.category,
                    "priority": ticket_data.priority,
                    "ticket_metadata": Json(ticket_data.ticket_metadata)
                }
            )
            
            result = cursor.fetchone()
            
            response = {
                "id": result["id"],
                "status": result["status"],
                "created_at": result["created_at"].isoformat(),
                "error_message": None
            }
            
            logger.info(f"Ticket created successfully: ID={result['id']}")
            return response
            
    except Exception as e:
        error_msg = f"Database error: {str(e)}"
        logger.error(error_msg)
        return {
            "id": -1,
            "status": "error",
            "created_at": datetime.utcnow().isoformat(),
            "error_message": error_msg
        }