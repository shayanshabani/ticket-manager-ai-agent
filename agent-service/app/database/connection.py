from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager
from typing import Generator
import logging

from app.config import get_settings
from app.database.models import Base

logger = logging.getLogger(__name__)

# Global engine and session factory
_engine = None
_SessionLocal = None


def initialize_database() -> None:
    """Initialize database engine and create tables if needed."""
    global _engine, _SessionLocal
    
    if _engine is not None:
        logger.warning("Database engine already initialized")
        return
    
    settings = get_settings()
    
    # Create engine with connection pooling
    _engine = create_engine(
        settings.database_url,
        pool_size=10,
        max_overflow=20,
        pool_pre_ping=True,  # Verify connections before using
        echo=False  # Set to True for SQL debugging
    )
    
    # Create session factory
    _SessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=_engine
    )
    
    logger.info("Database engine initialized successfully")
    
    # Note: We don't create tables here since they're created by init.sql
    # But we verify the connection works
    try:
        with _engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Database connection verified")
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        raise


def close_database() -> None:
    """Close database connections."""
    global _engine, _SessionLocal
    
    if _engine is not None:
        _engine.dispose()
        _engine = None
        _SessionLocal = None
        logger.info("Database engine closed")


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """
    Context manager for database sessions.
    
    Yields:
        SQLAlchemy Session instance
    """
    if _SessionLocal is None:
        raise RuntimeError("Database not initialized. Call initialize_database() first.")
    
    session = _SessionLocal()
    try:
        yield session
    except Exception as e:
        session.rollback()
        logger.error(f"Database session error: {e}")
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """
    Dependency for FastAPI to inject database sessions.
    
    Yields:
        SQLAlchemy Session instance
    """
    with get_db_session() as session:
        yield session