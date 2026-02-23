"""
Conversation Summarization
Gen AI Engineer owns: Summarization strategy for old conversations
"""
import psycopg
from pgvector.psycopg import register_vector
from typing import List, Dict, Any
from datetime import datetime, timedelta
import json
from config.settings import settings
from utils.embeddings import get_embedding
from llm.client import LLMClient


def get_db_connection():
    """Get database connection with pgvector registered."""
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


class ConversationSummarizer:
    """
    Handles conversation summarization for memory compression.
    YOU design how conversations are summarized!
    """

    def __init__(self):
        self.llm_client = LLMClient()

    def summarize_conversation(
        self,
        messages: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Summarize a conversation using LLM.

        Args:
            messages: List of message dicts with 'role' and 'content'

        Returns:
            Summary dict with:
            - summary: Main summary text
            - topics: List of topics discussed
            - key_points: Important points
            - entities: People, places, things mentioned
        """
        if not messages:
            return {
                'summary': '',
                'topics': [],
                'key_points': [],
                'entities': []
            }

        # Format conversation for LLM
        conversation_text = self._format_messages(messages)

        # Create summarization prompt
        prompt = f"""Analyze this conversation and provide:

Conversation:
{conversation_text}

Please provide:
1. A 2-3 sentence summary
2. Main topics discussed (max 5)
3. Key points or conclusions (max 5)
4. Important entities mentioned (people, products, concepts)

Format as JSON:
{{
    "summary": "...",
    "topics": ["topic1", "topic2"],
    "key_points": ["point1", "point2"],
    "entities": ["entity1", "entity2"]
}}
"""

        try:
            response = self.llm_client.generate(
                prompt=prompt,
                temperature=0.3,  # Lower temperature for factual summarization
                max_tokens=500
            )

            # Parse JSON response
            summary_data = json.loads(response)

            return summary_data

        except Exception as e:
            print(f"Error summarizing conversation: {e}")
            # Fallback: simple summary
            return {
                'summary': f"Conversation with {len(messages)} messages",
                'topics': [],
                'key_points': [],
                'entities': []
            }

    def _format_messages(self, messages: List[Dict[str, Any]]) -> str:
        """Format messages for LLM input."""
        formatted = []
        for msg in messages:
            formatted.append(f"{msg['role'].title()}: {msg['content']}")
        return "\n".join(formatted)

    def save_summary(
        self,
        session_id: str,
        user_id: str,
        summary_data: Dict[str, Any],
        message_count: int,
        start_time: datetime,
        end_time: datetime
    ) -> int:
        """
        Save conversation summary to database.

        Args:
            session_id: Session identifier
            user_id: User identifier
            summary_data: Summary from summarize_conversation
            message_count: Number of messages summarized
            start_time: Conversation start time
            end_time: Conversation end time

        Returns:
            Summary ID
        """
        # Generate embedding for summary
        summary_embedding = get_embedding(summary_data['summary'])

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                INSERT INTO conversation_summaries
                (user_id, session_id, summary, summary_embedding,
                 topics, key_entities, message_count, start_time, end_time)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """, (
                user_id,
                session_id,
                summary_data['summary'],
                summary_embedding,
                summary_data['topics'],
                summary_data['entities'],
                message_count,
                start_time,
                end_time
            ))

            summary_id = cursor.fetchone()[0]
            conn.commit()

            return summary_id

        except Exception as e:
            conn.rollback()
            print(f"Error saving summary: {e}")
            raise
        finally:
            cursor.close()
            conn.close()

    def summarize_old_sessions(
        self,
        days_old: int = None
    ) -> int:
        """
        Summarize conversations older than N days.
        This runs as a background job!

        Args:
            days_old: Days threshold (default from settings)

        Returns:
            Number of sessions summarized
        """
        days_old = days_old or settings.summarize_after_days
        cutoff_date = datetime.now() - timedelta(days=days_old)

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            # Find sessions that need summarization
            cursor.execute("""
                SELECT
                    m.session_id,
                    m.user_id,
                    MIN(m.timestamp) as start_time,
                    MAX(m.timestamp) as end_time,
                    COUNT(*) as message_count
                FROM messages m
                LEFT JOIN conversation_summaries cs ON m.session_id = cs.session_id
                WHERE m.timestamp < %s
                AND cs.id IS NULL
                GROUP BY m.session_id, m.user_id
            """, (cutoff_date,))

            sessions_to_summarize = cursor.fetchall()

            summarized_count = 0

            for session_id, user_id, start_time, end_time, msg_count in sessions_to_summarize:
                try:
                    # Get messages
                    cursor.execute("""
                        SELECT role, content
                        FROM messages
                        WHERE session_id = %s
                        ORDER BY timestamp
                    """, (session_id,))

                    messages = [
                        {'role': row[0], 'content': row[1]}
                        for row in cursor.fetchall()
                    ]

                    # Summarize
                    summary_data = self.summarize_conversation(messages)

                    # Save summary
                    self.save_summary(
                        session_id,
                        user_id,
                        summary_data,
                        msg_count,
                        start_time,
                        end_time
                    )

                    summarized_count += 1

                except Exception as e:
                    print(f"Error summarizing session {session_id}: {e}")
                    continue

            return summarized_count

        finally:
            cursor.close()
            conn.close()

    def search_summaries(
        self,
        user_id: str,
        query: str,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search conversation summaries semantically.

        Args:
            user_id: User identifier
            query: Search query
            limit: Maximum results

        Returns:
            List of relevant summaries
        """
        query_embedding = get_embedding(query)

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                SELECT
                    session_id,
                    summary,
                    topics,
                    key_entities,
                    start_time,
                    end_time,
                    message_count,
                    1 - (summary_embedding <=> %s::vector) AS similarity
                FROM conversation_summaries
                WHERE user_id = %s
                ORDER BY summary_embedding <=> %s::vector
                LIMIT %s
            """, (query_embedding, user_id, query_embedding, limit))

            results = []
            for row in cursor.fetchall():
                results.append({
                    'session_id': row[0],
                    'summary': row[1],
                    'topics': row[2],
                    'entities': row[3],
                    'start_time': row[4],
                    'end_time': row[5],
                    'message_count': row[6],
                    'similarity': float(row[7])
                })

            return results

        finally:
            cursor.close()
            conn.close()


# Global instance
conversation_summarizer = ConversationSummarizer()
