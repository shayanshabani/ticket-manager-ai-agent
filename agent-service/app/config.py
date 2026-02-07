from pydantic_settings import BaseSettings
from functools import lru_cache
from pydantic import ConfigDict


class Settings(BaseSettings):
    """Agent service configuration."""
    
    # Database
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "ai_agent_db"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"
    
    # OpenAI
    openai_api_key: str = "aa-XXX"
    openai_base_url: str = "https://api.avalai.ir/v1"
    agent_model: str = "gpt-4o-mini"
    temperature: float = 0.7
    
    # MCP Server
    mcp_server_url: str = "http://mcp-server:8001"
    
    # RAG Configuration
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k_results: int = 5
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    
    # Service
    agent_service_port: int = 8000
    
    # Paths
    new_docs_path: str = "/app/new-docs"
    processed_docs_path: str = "/app/processed-docs"
    
    @property
    def database_url(self) -> str:
        """Construct PostgreSQL connection URL."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
    
    model_config = ConfigDict(
        env_file=".env",
        extra="ignore"
    )


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()