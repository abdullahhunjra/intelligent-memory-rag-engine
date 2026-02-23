"""
Memory Retrieval
Gen AI Engineer owns: Semantic search and context retrieval strategy
"""
import psycopg
from pgvector.psycopg import register_vector
from typing import List, Dict, Any, Optional
from config.settings import settings
from utils.embeddings import get_embedding


def get_db_connection():
    """Get database connection with pgvector registered."""
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


class MemoryRetrieval:
    """
    Handles retrieval of relevant conversation context.
    YOU design the retrieval strategy!
    """

    def semantic_search(
        self,
        user_id: str,
        query: str,
        limit: int = None,
        similarity_threshold: float = None
    ) -> List[Dict[str, Any]]:
        """
        Semantic search across user's conversation history.

        This is the CORE of memory retrieval!

        Args:
            user_id: User identifier
            query: Search query
            limit: Maximum results (default from settings)
            similarity_threshold: Minimum similarity (default from settings)

        Returns:
            List of relevant messages with similarity scores
        """
        limit = limit or settings.memory_retrieval_limit
        similarity_threshold = similarity_threshold or settings.similarity_threshold

        # Generate query embedding
        query_embedding = get_embedding(query)

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            # Vector similarity search with cosine distance
            cursor.execute("""
                SELECT
                    id,
                    session_id,
                    role,
                    content,
                    timestamp,
                    metadata,
                    1 - (embedding <=> %s::vector) AS similarity
                FROM messages
                WHERE user_id = %s
                AND 1 - (embedding <=> %s::vector) >= %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """, (
                query_embedding,
                user_id,
                query_embedding,
                similarity_threshold,
                query_embedding,
                limit
            ))

            results = []
            for row in cursor.fetchall():
                results.append({
                    'id': row[0],
                    'session_id': row[1],
                    'role': row[2],
                    'content': row[3],
                    'timestamp': row[4],
                    'metadata': row[5],
                    'similarity': float(row[6])
                })

            return results

        finally:
            cursor.close()
            conn.close()

    def keyword_search(
        self,
        user_id: str,
        keywords: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Keyword-based search (backup for semantic search).

        Args:
            user_id: User identifier
            keywords: Keywords to search
            limit: Maximum results

        Returns:
            List of matching messages
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                SELECT
                    id,
                    session_id,
                    role,
                    content,
                    timestamp,
                    metadata,
                    ts_rank(
                        to_tsvector('english', content),
                        plainto_tsquery('english', %s)
                    ) AS rank
                FROM messages
                WHERE user_id = %s
                AND to_tsvector('english', content) @@ plainto_tsquery('english', %s)
                ORDER BY rank DESC
                LIMIT %s
            """, (keywords, user_id, keywords, limit))

            results = []
            for row in cursor.fetchall():
                results.append({
                    'id': row[0],
                    'session_id': row[1],
                    'role': row[2],
                    'content': row[3],
                    'timestamp': row[4],
                    'metadata': row[5],
                    'rank': float(row[6])
                })

            return results

        finally:
            cursor.close()
            conn.close()

    def hybrid_search(
        self,
        user_id: str,
        query: str,
        limit: int = None
    ) -> List[Dict[str, Any]]:
        """
        Combine semantic and keyword search for best results.

        Args:
            user_id: User identifier
            query: Search query
            limit: Maximum results

        Returns:
            Deduplicated and ranked results
        """
        limit = limit or settings.memory_retrieval_limit

        # Get both types of results
        semantic_results = self.semantic_search(user_id, query, limit=limit)
        keyword_results = self.keyword_search(user_id, query, limit=limit)

        # Deduplicate by message ID
        seen_ids = set()
        combined_results = []

        # Prioritize semantic search results
        for result in semantic_results:
            if result['id'] not in seen_ids:
                result['search_type'] = 'semantic'
                combined_results.append(result)
                seen_ids.add(result['id'])

        # Add keyword results if not already present
        for result in keyword_results:
            if result['id'] not in seen_ids and len(combined_results) < limit:
                result['search_type'] = 'keyword'
                result['similarity'] = result['rank']  # Normalize
                combined_results.append(result)
                seen_ids.add(result['id'])

        return combined_results[:limit]

    def get_recent_context(
        self,
        session_id: str,
        limit: int = None
    ) -> List[Dict[str, Any]]:
        """
        Get recent messages from current session.

        Args:
            session_id: Session identifier
            limit: Maximum messages (default from settings)

        Returns:
            Recent messages in chronological order
        """
        limit = limit or settings.memory_window_size

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                SELECT
                    id,
                    role,
                    content,
                    timestamp,
                    metadata
                FROM messages
                WHERE session_id = %s
                ORDER BY timestamp DESC
                LIMIT %s
            """, (session_id, limit))

            # Reverse to get chronological order
            results = []
            for row in reversed(cursor.fetchall()):
                results.append({
                    'id': row[0],
                    'role': row[1],
                    'content': row[2],
                    'timestamp': row[3],
                    'metadata': row[4]
                })

            return results

        finally:
            cursor.close()
            conn.close()

    def build_context_for_llm(
        self,
        user_id: str,
        current_query: str,
        session_id: Optional[str] = None,
        include_semantic: bool = True,
        include_recent: bool = True
    ) -> Dict[str, Any]:
        """
        Build complete context for LLM including:
        - Recent conversation (short-term memory)
        - Relevant past conversations (long-term memory)

        This is what you pass to the LLM!

        Args:
            user_id: User identifier
            current_query: Current user query
            session_id: Current session (optional)
            include_semantic: Include semantic search results
            include_recent: Include recent session messages

        Returns:
            Complete context dict for LLM
        """
        context = {
            'recent_messages': [],
            'relevant_past': [],
            'query': current_query
        }

        # Get recent conversation from current session
        if include_recent and session_id:
            context['recent_messages'] = self.get_recent_context(session_id)

        # Get semantically relevant past conversations
        if include_semantic:
            context['relevant_past'] = self.semantic_search(
                user_id,
                current_query
            )

        return context

    def format_context_for_prompt(self, context: Dict[str, Any]) -> str:
        """
        Format context into a string for LLM prompt.

        Args:
            context: Context from build_context_for_llm

        Returns:
            Formatted context string
        """
        from datetime import datetime

        parts = []

        # Recent conversation
        if context['recent_messages']:
            parts.append("=== Recent Conversation ===")
            for msg in context['recent_messages']:
                parts.append(f"{msg['role'].title()}: {msg['content']}")
            parts.append("")

        # Relevant past
        if context['relevant_past']:
            parts.append("=== Relevant Past Conversations ===")
            for msg in context['relevant_past']:
                # Handle both datetime objects and strings
                timestamp = msg['timestamp']
                if isinstance(timestamp, str):
                    try:
                        timestamp = datetime.fromisoformat(timestamp)
                    except ValueError:
                        timestamp = None

                if timestamp and hasattr(timestamp, 'strftime'):
                    date_str = timestamp.strftime('%Y-%m-%d')
                else:
                    date_str = "Unknown date"

                parts.append(
                    f"[{date_str}] "
                    f"{msg['role'].title()}: {msg['content']}"
                )
            parts.append("")

        return "\n".join(parts)


# Global instance
memory_retrieval = MemoryRetrieval()
