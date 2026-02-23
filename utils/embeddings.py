"""
Embedding Utilities
Gen AI Engineer owns: Embedding generation and caching
"""
from typing import List
from openai import OpenAI
from config.settings import settings
import hashlib
import json

# Initialize OpenAI client
client = OpenAI(api_key=settings.openai_api_key)


def get_embedding(text: str) -> List[float]:
    """
    Generate embedding for text using OpenAI.
    
    Args:
        text: Text to embed
        
    Returns:
        Embedding vector (1536 dimensions for ada-002)
    """
    if not text or not text.strip():
        raise ValueError("Text cannot be empty")
    
    # Clean text
    text = text.strip().replace("\n", " ")
    
    try:
        response = client.embeddings.create(
            input=text,
            model=settings.embedding_model
        )
        
        embedding = response.data[0].embedding
        return embedding
        
    except Exception as e:
        print(f"Error generating embedding: {e}")
        raise


def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for multiple texts in batch.
    More efficient than calling get_embedding repeatedly.
    
    Args:
        texts: List of texts to embed
        
    Returns:
        List of embedding vectors
    """
    if not texts:
        return []
    
    # Clean texts
    cleaned_texts = [text.strip().replace("\n", " ") for text in texts]
    
    try:
        response = client.embeddings.create(
            input=cleaned_texts,
            model=settings.embedding_model
        )
        
        embeddings = [item.embedding for item in response.data]
        return embeddings
        
    except Exception as e:
        print(f"Error generating batch embeddings: {e}")
        raise


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate cosine similarity between two vectors.
    
    Args:
        vec1: First vector
        vec2: Second vector
        
    Returns:
        Similarity score (0.0 to 1.0)
    """
    import math
    
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a * a for a in vec1))
    magnitude2 = math.sqrt(sum(b * b for b in vec2))
    
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    
    return dot_product / (magnitude1 * magnitude2)


def get_embedding_cache_key(text: str) -> str:
    """
    Generate cache key for embedding.
    
    Args:
        text: Text to generate key for
        
    Returns:
        Cache key (MD5 hash)
    """
    return hashlib.md5(text.encode()).hexdigest()


# Optional: Cached embedding function
_embedding_cache = {}

def get_embedding_cached(text: str, use_cache: bool = True) -> List[float]:
    """
    Get embedding with optional in-memory caching.
    
    Args:
        text: Text to embed
        use_cache: Whether to use cache
        
    Returns:
        Embedding vector
    """
    if not use_cache:
        return get_embedding(text)
    
    cache_key = get_embedding_cache_key(text)
    
    if cache_key in _embedding_cache:
        return _embedding_cache[cache_key]
    
    embedding = get_embedding(text)
    _embedding_cache[cache_key] = embedding
    
    return embedding
