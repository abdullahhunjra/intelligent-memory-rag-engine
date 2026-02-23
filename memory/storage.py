"""
Memory Storage
Gen AI Engineer owns: Conversation memory storage strategy
"""
import psycopg
from pgvector.psycopg import register_vector
from typing import List, Dict, Any
from datetime import datetime
from config.settings import settings
from utils.embeddings import get_embedding
import json


def get_db_connection():
    """Get database connection with pgvector registered."""
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


class MemoryStorage:
    """
    Handles storage of conversation messages with embeddings.
    YOU design the memory storage strategy!
    """

    def save_message(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        metadata: Dict[str, Any] = None
    ) -> int:
        """
        Save a message with its embedding.

        Args:
            user_id: User identifier
            session_id: Conversation session ID
            role: 'user' or 'assistant'
            content: Message content
            metadata: Optional metadata (dict)

        Returns:
            Message ID
        """
        # Generate embedding for semantic search
        embedding = get_embedding(content)

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                INSERT INTO messages
                (user_id, session_id, role, content, embedding, metadata, timestamp)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """, (
                user_id,
                session_id,
                role,
                content,
                embedding,
                json.dumps(metadata or {}),
                datetime.now()
            ))

            message_id = cursor.fetchone()[0]
            conn.commit()

            return message_id

        except Exception as e:
            conn.rollback()
            print(f"Error saving message: {e}")
            raise
        finally:
            cursor.close()
            conn.close()

    def save_messages_batch(
        self,
        messages: List[Dict[str, Any]]
    ) -> List[int]:
        """
        Save multiple messages efficiently.

        Args:
            messages: List of message dicts with keys:
                     user_id, session_id, role, content, metadata

        Returns:
            List of message IDs
        """
        from utils.embeddings import get_embeddings_batch

        # Generate embeddings for all messages at once
        contents = [msg['content'] for msg in messages]
        embeddings = get_embeddings_batch(contents)

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            ids = []
            for msg, embedding in zip(messages, embeddings):
                cursor.execute("""
                    INSERT INTO messages
                    (user_id, session_id, role, content, embedding, metadata, timestamp)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                """, (
                    msg['user_id'],
                    msg['session_id'],
                    msg['role'],
                    msg['content'],
                    embedding,
                    json.dumps(msg.get('metadata', {})),
                    datetime.now()
                ))
                ids.append(cursor.fetchone()[0])

            conn.commit()
            return ids

        except Exception as e:
            conn.rollback()
            print(f"Error saving messages batch: {e}")
            raise
        finally:
            cursor.close()
            conn.close()

    def get_conversation_history(
        self,
        session_id: str,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Get recent conversation history for a session.

        Args:
            session_id: Session identifier
            limit: Maximum messages to retrieve

        Returns:
            List of messages (chronological order)
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                SELECT id, role, content, timestamp, metadata
                FROM messages
                WHERE session_id = %s
                ORDER BY timestamp ASC
                LIMIT %s
            """, (session_id, limit))

            messages = []
            for row in cursor.fetchall():
                messages.append({
                    'id': row[0],
                    'role': row[1],
                    'content': row[2],
                    'timestamp': row[3],
                    'metadata': row[4]
                })

            return messages

        finally:
            cursor.close()
            conn.close()

    def get_user_sessions(
        self,
        user_id: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Get recent sessions for a user.

        Args:
            user_id: User identifier
            limit: Maximum sessions to retrieve

        Returns:
            List of session info
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                SELECT
                    session_id,
                    MIN(timestamp) as start_time,
                    MAX(timestamp) as end_time,
                    COUNT(*) as message_count
                FROM messages
                WHERE user_id = %s
                GROUP BY session_id
                ORDER BY MAX(timestamp) DESC
                LIMIT %s
            """, (user_id, limit))

            sessions = []
            for row in cursor.fetchall():
                sessions.append({
                    'session_id': row[0],
                    'start_time': row[1],
                    'end_time': row[2],
                    'message_count': row[3]
                })

            return sessions

        finally:
            cursor.close()
            conn.close()

    def delete_session(self, session_id: str) -> int:
        """
        Delete all messages in a session.

        Args:
            session_id: Session to delete

        Returns:
            Number of messages deleted
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                DELETE FROM messages
                WHERE session_id = %s
            """, (session_id,))

            deleted_count = cursor.rowcount
            conn.commit()

            return deleted_count

        except Exception as e:
            conn.rollback()
            print(f"Error deleting session: {e}")
            raise
        finally:
            cursor.close()
            conn.close()


# Global instance
memory_storage = MemoryStorage()
