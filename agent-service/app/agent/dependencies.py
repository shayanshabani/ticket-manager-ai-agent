from dataclasses import dataclass
from typing import Optional, List, Dict, Any

from app.rag.retrieval import DocumentRetriever

@dataclass
class AgentDependencies:
    """
    Dependencies injected into the agent for each request.
    
    This allows the agent to access RAG retrieval and MCP tools.
    """
    
    # RAG components
    retriever: DocumentRetriever
    
    # Conversation context (optional)
    conversation_history: Optional[List[Dict[str, str]]] = None
    
    # Retrieved context for current query
    retrieved_context: Optional[str] = None
    
    def __post_init__(self):
        """Initialize empty conversation history if not provided."""
        if self.conversation_history is None:
            self.conversation_history = []


def create_agent_dependencies() -> AgentDependencies:
    """
    Factory function to create agent dependencies.
    
    Returns:
        Initialized AgentDependencies instance
    """
    return AgentDependencies(
        retriever=DocumentRetriever(),
    )