"""
Document Retriever
Gen AI Engineer owns: Document retrieval strategy for RAG
"""
import psycopg
from pgvector.psycopg import register_vector
from typing import List, Dict, Any
from config.settings import settings
from utils.embeddings import get_embedding


def get_db_connection():
    """Get database connection with pgvector registered."""
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


class DocumentRetriever:
    """
    Retrieves relevant documents for RAG.
    YOU design the retrieval strategy!
    """

    def retrieve(
        self,
        query: str,
        k: int = None,
        threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for query.

        Args:
            query: Search query
            k: Number of documents to retrieve
            threshold: Minimum similarity score

        Returns:
            List of relevant documents with metadata
        """
        k = k or settings.rag_retrieval_k

        # Generate query embedding
        query_embedding = get_embedding(query)

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            # Vector similarity search
            cursor.execute("""
                SELECT
                    id,
                    content,
                    metadata,
                    source,
                    1 - (embedding <=> %s::vector) AS similarity
                FROM documents
                WHERE 1 - (embedding <=> %s::vector) >= %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """, (
                query_embedding,
                query_embedding,
                threshold,
                query_embedding,
                k
            ))

            results = []
            for row in cursor.fetchall():
                results.append({
                    'id': row[0],
                    'content': row[1],
                    'metadata': row[2] or {},
                    'source': row[3],
                    'similarity': float(row[4])
                })

            return results

        finally:
            cursor.close()
            conn.close()

    def retrieve_with_reranking(
        self,
        query: str,
        k: int = None,
        initial_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve with two-stage reranking.

        Stage 1: Get more candidates with vector search
        Stage 2: Rerank with LLM for best results

        Args:
            query: Search query
            k: Final number of documents
            initial_k: Initial candidates to retrieve

        Returns:
            Reranked documents
        """
        k = k or settings.rag_retrieval_k

        # Stage 1: Get candidates
        candidates = self.retrieve(query, k=initial_k)

        if not settings.enable_reranking or len(candidates) <= k:
            return candidates[:k]

        # Stage 2: Rerank (simplified - in production use dedicated reranker)
        # For now, just return top k by similarity
        return candidates[:k]

    def hybrid_retrieve(
        self,
        query: str,
        k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Hybrid retrieval: Vector + keyword search.

        Args:
            query: Search query
            k: Number of documents

        Returns:
            Combined results
        """
        k = k or settings.rag_retrieval_k

        # Vector search
        vector_results = self.retrieve(query, k=k)

        # Keyword search
        keyword_results = self._keyword_search(query, k=k)

        # Deduplicate and combine
        seen_ids = set()
        combined = []

        for result in vector_results:
            if result['id'] not in seen_ids:
                combined.append(result)
                seen_ids.add(result['id'])

        for result in keyword_results:
            if result['id'] not in seen_ids and len(combined) < k:
                combined.append(result)
                seen_ids.add(result['id'])

        return combined[:k]

    def _keyword_search(
        self,
        query: str,
        k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Keyword-based search using PostgreSQL full-text search.

        Args:
            query: Search query
            k: Number of results

        Returns:
            Matching documents
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                SELECT
                    id,
                    content,
                    metadata,
                    source,
                    ts_rank(
                        to_tsvector('english', content),
                        plainto_tsquery('english', %s)
                    ) AS rank
                FROM documents
                WHERE to_tsvector('english', content) @@ plainto_tsquery('english', %s)
                ORDER BY rank DESC
                LIMIT %s
            """, (query, query, k))

            results = []
            for row in cursor.fetchall():
                results.append({
                    'id': row[0],
                    'content': row[1],
                    'metadata': row[2] or {},
                    'source': row[3],
                    'rank': float(row[4])
                })

            return results

        finally:
            cursor.close()
            conn.close()


# Global instance
document_retriever = DocumentRetriever()
