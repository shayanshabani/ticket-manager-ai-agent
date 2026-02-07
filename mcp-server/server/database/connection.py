import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.pool import SimpleConnectionPool
from contextlib import contextmanager
from typing import Generator
import logging

from server.config import get_settings

logger = logging.getLogger(__name__)

# Global connection pool
_connection_pool = None


def initialize_pool(min_conn: int = 1, max_conn: int = 10) -> None:
    """Initialize the database connection pool."""
    global _connection_pool
    
    if _connection_pool is not None:
        logger.warning("Connection pool already initialized")
        return
    
    settings = get_settings()
    
    try:
        _connection_pool = SimpleConnectionPool(
            min_conn,
            max_conn,
            host=settings.postgres_host,
            port=settings.postgres_port,
            database=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
        )
        logger.info("Database connection pool initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize connection pool: {e}")
        raise


def close_pool() -> None:
    """Close all connections in the pool."""
    global _connection_pool
    
    if _connection_pool is not None:
        _connection_pool.closeall()
        _connection_pool = None
        logger.info("Database connection pool closed")


@contextmanager
def get_db_connection() -> Generator:
    """
    Context manager for database connections.
    
    Yields:
        Database connection with RealDictCursor (returns rows as dictionaries)
    """
    if _connection_pool is None:
        raise RuntimeError("Connection pool not initialized. Call initialize_pool() first.")
    
    conn = _connection_pool.getconn()
    try:
        yield conn
    finally:
        _connection_pool.putconn(conn)


@contextmanager
def get_db_cursor(commit: bool = False) -> Generator:
    """
    Context manager for database cursor operations.
    
    Args:
        commit: Whether to commit the transaction on success
        
    Yields:
        Database cursor (RealDictCursor)
    """
    with get_db_connection() as conn:
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        try:
            yield cursor
            if commit:
                conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Database operation failed: {e}")
            raise
        finally:
            cursor.close()