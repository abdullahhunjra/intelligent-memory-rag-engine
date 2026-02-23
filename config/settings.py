"""
Configuration Management
Gen AI Engineer owns: AI/LLM configurations
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # =========================================================================
    # DATABASE - You define what AI needs
    # =========================================================================
    database_url: str
    
    # =========================================================================
    # OPENAI - YOU OWN THIS
    # =========================================================================
    openai_api_key: str
    embedding_model: str = "text-embedding-ada-002"
    chat_model: str = "gpt-4"
    chat_temperature: float = 0.7
    max_tokens: int = 1000
    
    # =========================================================================
    # LANGFUSE - YOU OWN THIS (Observability)
    # =========================================================================
    langfuse_public_key: str
    langfuse_secret_key: str
    langfuse_host: str = "https://cloud.langfuse.com"
    
    # =========================================================================
    # MEMORY SETTINGS - YOU OWN THIS
    # =========================================================================
    # How many messages to retrieve for context
    memory_retrieval_limit: int = 5
    
    # Similarity threshold (0.0 to 1.0)
    similarity_threshold: float = 0.7
    
    # Window size for sliding window memory
    memory_window_size: int = 10
    
    # Enable summarization for old conversations
    enable_summarization: bool = True
    
    # Summarize conversations older than N days
    summarize_after_days: int = 7
    
    # =========================================================================
    # RAG SETTINGS - YOU OWN THIS
    # =========================================================================
    # Number of documents to retrieve
    rag_retrieval_k: int = 3
    
    # Chunk size for document splitting
    chunk_size: int = 500
    chunk_overlap: int = 50
    
    # Reranking enabled
    enable_reranking: bool = False
    
    # =========================================================================
    # OPTIONAL: Redis (Backend team sets up, you use for caching)
    # =========================================================================
    redis_url: Optional[str] = None
    cache_ttl: int = 300  # 5 minutes
    
    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "extra": "ignore"
    }


# Global settings instance
settings = Settings()
