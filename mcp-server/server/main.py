#!/usr/bin/env python3
"""
MCP Server for ticket creation using FastMCP.

This server exposes tools that the agent can call via the MCP protocol.
Currently implements: create_ticket
"""

import logging
from contextlib import asynccontextmanager

from fastmcp import FastMCP

from server.config import get_settings
from server.database.connection import initialize_pool, close_pool
from server.tools.tickets import create_ticket

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    """Lifecycle manager for the MCP server."""
    logger.info("Starting MCP server...")
    
    # Initialize database connection pool
    initialize_pool(min_conn=2, max_conn=10)
    logger.info("Database connection pool initialized")
    
    yield
    
    # Cleanup
    logger.info("Shutting down MCP server...")
    close_pool()
    logger.info("Database connection pool closed")


# Initialize FastMCP server
mcp = FastMCP(
    "Ticket Management Server",
    lifespan=lifespan
)


# Register the create_ticket tool
@mcp.tool()
def create_ticket_tool(
    title: str,
    description: str,
    category: str,
    priority: str,
    ticket_metadata: dict = None
) -> dict:
    """
    Create a new support/operational ticket.
    
    This tool allows creating tickets for technical issues, operational requests,
    support needs, or other purposes. All ticket information is stored in the database.
    
    Args:
        title: Brief title describing the ticket (max 500 characters)
        description: Detailed description of the issue or request
        category: Ticket category - must be one of: technical, operational, support, other
        priority: Ticket priority - must be one of: low, medium, high, critical
        ticket_metadata: Optional dictionary with additional information (e.g., requester info, tags)
        
    Returns:
        Dictionary containing:
            - id: Unique ticket ID
            - status: Ticket status (typically 'open' for new tickets)
            - created_at: ISO timestamp of creation
            - error_message: Error description if creation failed, None otherwise
            
    Examples:
        >>> create_ticket_tool(
        ...     title="Database connection timeout",
        ...     description="Users reporting slow queries on production DB",
        ...     category="technical",
        ...     priority="high",
        ...     ticket_metadata={"affected_service": "api-gateway"}
        ... )
        {
            "id": 42,
            "status": "open",
            "created_at": "2024-02-07T10:30:00",
            "error_message": null
        }
    """
    logger.info(f"Tool called: create_ticket - {title}")
    logger.info(f"Tool called: create_ticket - {description}")
    logger.info(f"Tool called: create_ticket - {category}")
    logger.info(f"Tool called: create_ticket - {priority}")
    if ticket_metadata is None:
        ticket_metadata = {}
    logger.info(f"Tool called: create_ticket - {ticket_metadata}")

    result = create_ticket(
        title=title,
        description=description,
        category=category,
        priority=priority,
        ticket_metadata=ticket_metadata
    )
    return result


def run_server():
    """Run the MCP server."""
    settings = get_settings()
    
    logger.info(f"Starting MCP server on port {settings.mcp_server_port}")
    logger.info(f"Database: {settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}")
    
    # Run the FastMCP server
    mcp.run(
        transport="sse",  # Server-Sent Events transport
        host="0.0.0.0",
        port=settings.mcp_server_port
    )


if __name__ == "__main__":
    run_server()