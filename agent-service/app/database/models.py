from sqlalchemy import Column, Integer, String, Text, TIMESTAMP, Index, CheckConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector

Base = declarative_base()


class DocumentChunk(Base):
    """Document chunk with vector embedding for RAG."""
    
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    document_name = Column(String(500), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    embedding = Column(Vector(1536))  # OpenAI embeddings are 1536-dimensional
    doc_metadata = Column(JSONB, default={})
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now())
    
    __table_args__ = (
        Index('document_chunks_doc_name_idx', 'document_name'),
        Index(
            'document_chunks_embedding_idx',
            'embedding',
            postgresql_using='ivfflat',
            postgresql_with={'lists': 100},
            postgresql_ops={'embedding': 'vector_cosine_ops'}
        ),
    )
    
    def __repr__(self):
        return f"<DocumentChunk(id={self.id}, doc={self.document_name}, chunk={self.chunk_index})>"


class Ticket(Base):
    """Ticket model for reference (actual inserts via MCP)."""
    
    __tablename__ = "tickets"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(500), nullable=False)
    description = Column(Text, nullable=False)
    category = Column(
        String(100),
        nullable=False,
        index=True
    )
    priority = Column(
        String(50),
        nullable=False,
        index=True
    )
    status = Column(
        String(50),
        nullable=False,
        default='open',
        index=True
    )
    ticket_metadata = Column(JSONB, default={})
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), index=True)
    updated_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), onupdate=func.now())
    
    __table_args__ = (
        CheckConstraint(
            "category IN ('technical', 'operational', 'support', 'other')",
            name='tickets_category_check'
        ),
        CheckConstraint(
            "priority IN ('low', 'medium', 'high', 'critical')",
            name='tickets_priority_check'
        ),
        CheckConstraint(
            "status IN ('open', 'in_progress', 'resolved', 'closed')",
            name='tickets_status_check'
        ),
    )
    
    def __repr__(self):
        return f"<Ticket(id={self.id}, title={self.title[:30]}, status={self.status})>"