from typing import List, Dict, Any
from sqlalchemy import text
import logging

from app.config import get_settings
from app.database.connection import get_db_session
from app.rag.embeddings import EmbeddingGenerator

logger = logging.getLogger(__name__)


class DocumentRetriever:
    """
    Retrieve relevant document chunks using vector similarity search.
    
    Uses pgvector's cosine similarity for efficient nearest neighbor search.
    """
    
    def __init__(self):
        settings = get_settings()
        self.top_k = settings.top_k_results
        self.embedding_generator = EmbeddingGenerator()
    
    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """
        Retrieve most relevant document chunks for a query.
        
        Args:
            query: User query text
            top_k: Number of chunks to retrieve (defaults to config value)
            
        Returns:
            List of relevant chunks with metadata and similarity scores
        """
        k = top_k or self.top_k
        
        if not query.strip():
            logger.warning("Empty query provided")
            return []
        
        # Generate query embedding
        try:
            query_embedding = self.embedding_generator.generate_embedding(query)
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {e}")
            return []
        
        # Perform similarity search using pgvector
        try:
            with get_db_session() as session:
                # Use cosine distance (1 - cosine similarity)
                # Lower distance = higher similarity
                sql = text("""
                    SELECT 
                        id,
                        document_name,
                        chunk_index,
                        content,
                        doc_metadata,
                        1 - (embedding <=> :query_embedding) AS similarity_score
                    FROM document_chunks
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> :query_embedding
                    LIMIT :k
                """)
                
                result = session.execute(
                    sql,
                    {
                        "query_embedding": str(query_embedding),
                        "k": k
                    }
                )
                
                chunks = []
                for row in result:
                    chunks.append({
                        'id': row.id,
                        'document_name': row.document_name,
                        'chunk_index': row.chunk_index,
                        'content': row.content,
                        'doc_metadata': row.doc_metadata,
                        'similarity_score': float(row.similarity_score)
                    })
                
                logger.info(f"Retrieved {len(chunks)} chunks for query")
                
                if chunks:
                    logger.debug(f"Top similarity score: {chunks[0]['similarity_score']:.4f}")
                
                return chunks
                
        except Exception as e:
            logger.error(f"Failed to retrieve chunks: {e}")
            return []
    
    def format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Format retrieved chunks into context for the LLM.
        
        Args:
            chunks: List of retrieved chunks
            
        Returns:
            Formatted context string
        """
        if not chunks:
            return ""
        
        context_parts = ["=== RELEVANT KNOWLEDGE BASE EXCERPTS ===\n"]
        
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Document: {chunk['document_name']}, "
                f"Chunk: {chunk['chunk_index']}, "
                f"Relevance: {chunk['similarity_score']:.2%}]\n"
                f"{chunk['content']}\n"
            )
        
        context_parts.append("=== END OF KNOWLEDGE BASE EXCERPTS ===")
        
        return '\n'.join(context_parts)
    
    def check_if_rag_needed(self, query: str) -> bool:
        """
        Heuristic to determine if RAG retrieval is needed.
        
        This is a simple check - the agent itself will make the final decision.
        
        Args:
            query: User query
            
        Returns:
            True if RAG might be helpful
        """
        # Keywords that suggest need for internal knowledge
        rag_keywords = [
            'policy', 'policies', 'procedure', 'document', 'documentation',
            'guide', 'guideline', 'standard', 'requirement', 'specification',
            'internal', 'company', 'our', 'how do we', 'what is our',
            'according to', 'as per', 'compliance', 'regulation'
        ]
        
        query_lower = query.lower()
        
        for keyword in rag_keywords:
            if keyword in query_lower:
                return True
        
        return False