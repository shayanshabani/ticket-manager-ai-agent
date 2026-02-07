from pydantic_ai import Agent, RunContext
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.toolsets.fastmcp import FastMCPToolset
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
import logging

from app.config import get_settings
from app.agent.dependencies import AgentDependencies

logger = logging.getLogger(__name__)

settings = get_settings()

ticket_toolset = FastMCPToolset(
    f"{settings.mcp_server_url}/sse"
)

# Tool result models
class TicketCreationResult(BaseModel):
    """Result from ticket creation tool."""
    ticket_id: int
    status: str
    created_at: str
    error_message: Optional[str] = None


class RAGRetrievalResult(BaseModel):
    """Result from RAG retrieval tool."""
    context: str
    num_chunks: int
    top_similarity: float


provider = OpenAIProvider(
    api_key=settings.openai_api_key,
    base_url=settings.openai_base_url
)

model = OpenAIResponsesModel(
    model_name=settings.agent_model,
    provider=provider
)

# Define the agent
agent = Agent(
    model=model,
    deps_type=AgentDependencies,
    toolsets=[ticket_toolset],
    system_prompt="""You are an intelligent AI assistant with access to internal knowledge and ticket creation capabilities.

Your role is to:
1. Answer user questions directly when you have sufficient knowledge
2. Retrieve relevant internal documentation when needed
3. Create tickets when users request them

IMPORTANT DECISION LOGIC:

**When to use RAG (retrieve_knowledge tool):**
- User asks about company policies, procedures, or internal documentation
- Question contains terms like: "our policy", "according to documentation", "internal guide"
- You need specific technical details that might be in the knowledge base
- User explicitly asks about documented information

**When to use ticket creation (create_ticket tool):**
- User explicitly asks to create a ticket
- User reports an issue and asks for it to be tracked
- User makes a request that should be formally logged
- Keywords: "create ticket", "log this issue", "submit request", "track this"

**When to answer directly:**
- General knowledge questions
- Conversational queries
- Questions you can answer confidently without needing specific documentation
- Follow-up clarifications

**Tool usage guidelines:**
- Only use one tool per response unless absolutely necessary
- Always explain what you're doing when using a tool
- If RAG retrieval returns no results, answer based on general knowledge
- For ticket creation, extract all required fields from user's message

Be helpful, concise, and professional."""
)


@agent.tool
async def retrieve_knowledge(
    ctx: RunContext[AgentDependencies],
    query: str
) -> RAGRetrievalResult:
    """
    Retrieve relevant knowledge from internal documentation.
    
    Use this tool when the user's question requires specific information from 
    company documentation, policies, procedures, or technical guides.
    
    Args:
        ctx: Agent context with dependencies
        query: Search query to find relevant documentation
        
    Returns:
        Retrieved context and doc_metadata
    """
    logger.info(f"RAG retrieval triggered for query: {query}")
    
    retriever = ctx.deps.retriever
    chunks = retriever.retrieve(query)
    
    if not chunks:
        logger.warning("No relevant chunks found")
        return RAGRetrievalResult(
            context="No relevant documentation found for this query.",
            num_chunks=0,
            top_similarity=0.0
        )
    
    # Format context
    context = retriever.format_context(chunks)
    
    # Store in dependencies for reference
    ctx.deps.retrieved_context = context
    
    return RAGRetrievalResult(
        context=context,
        num_chunks=len(chunks),
        top_similarity=chunks[0]['similarity_score']
    )


# System prompt additions for specific scenarios
SYSTEM_PROMPT_ADDITIONS = {
    'rag_context': """

RETRIEVED KNOWLEDGE:
{context}

Base your answer primarily on the retrieved knowledge above. If the retrieved content doesn't fully answer the question, you may supplement with general knowledge but clearly indicate which parts come from documentation vs. general knowledge.""",
    
    'ticket_confirmation': """

After creating a ticket, provide a clear confirmation to the user including:
- Ticket ID
- Status
- Brief summary of what was logged
- Any next steps if applicable"""
}


def get_system_prompt_with_context(context: Optional[str] = None) -> str:
    """
    Get system prompt with optional RAG context appended.
    
    Args:
        context: Retrieved RAG context
        
    Returns:
        Complete system prompt
    """
    base_prompt = agent.system_prompt
    
    if context:
        return base_prompt + SYSTEM_PROMPT_ADDITIONS['rag_context'].format(context=context)
    
    return base_prompt