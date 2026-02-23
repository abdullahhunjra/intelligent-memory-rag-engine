"""
Document Processor
Gen AI Engineer owns: Document ingestion and chunking strategy
"""
import psycopg
from pgvector.psycopg import register_vector
from typing import List, Dict, Any
import json
from config.settings import settings
from utils.embeddings import get_embeddings_batch


def get_db_connection():
    """Get database connection with pgvector registered."""
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


class DocumentProcessor:
    """
    Processes and stores documents for RAG.
    YOU decide how documents are chunked and stored!
    """

    def chunk_text(
        self,
        text: str,
        chunk_size: int = None,
        chunk_overlap: int = None
    ) -> List[str]:
        """
        Split text into chunks.

        Args:
            text: Text to chunk
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks

        Returns:
            List of text chunks
        """
        chunk_size = chunk_size or settings.chunk_size
        chunk_overlap = chunk_overlap or settings.chunk_overlap

        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]

            # Try to end at sentence boundary
            if end < len(text):
                # Look for last period in chunk
                last_period = chunk.rfind('.')
                if last_period > chunk_size // 2:  # At least half the chunk
                    end = start + last_period + 1
                    chunk = text[start:end]

            chunks.append(chunk.strip())
            start = end - chunk_overlap

        return chunks

    def ingest_document(
        self,
        content: str,
        metadata: Dict[str, Any] = None,
        source: str = None
    ) -> int:
        """
        Ingest a single document.

        Args:
            content: Document content
            metadata: Optional metadata dict
            source: Source identifier

        Returns:
            Number of chunks created
        """
        # Chunk the document
        chunks = self.chunk_text(content)

        # Generate embeddings for all chunks
        embeddings = get_embeddings_batch(chunks)

        # Save to database
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            chunk_ids = []

            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                cursor.execute("""
                    INSERT INTO documents (content, embedding, metadata, source, chunk_index)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                """, (
                    chunk,
                    embedding,
                    json.dumps(metadata or {}),
                    source,
                    i
                ))

                chunk_id = cursor.fetchone()[0]
                chunk_ids.append(chunk_id)

            conn.commit()
            return len(chunk_ids)

        except Exception as e:
            conn.rollback()
            print(f"Error ingesting document: {e}")
            raise
        finally:
            cursor.close()
            conn.close()

    def ingest_documents_batch(
        self,
        documents: List[Dict[str, Any]]
    ) -> Dict[str, int]:
        """
        Ingest multiple documents efficiently.

        Args:
            documents: List of dicts with 'content', 'metadata', 'source'

        Returns:
            Stats dict
        """
        total_chunks = 0
        total_docs = len(documents)

        for doc in documents:
            try:
                chunks_created = self.ingest_document(
                    content=doc['content'],
                    metadata=doc.get('metadata'),
                    source=doc.get('source')
                )
                total_chunks += chunks_created
            except Exception as e:
                print(f"Error ingesting document from {doc.get('source')}: {e}")
                continue

        return {
            'documents_processed': total_docs,
            'chunks_created': total_chunks
        }

    def delete_by_source(self, source: str) -> int:
        """
        Delete all documents from a source.

        Args:
            source: Source identifier

        Returns:
            Number of chunks deleted
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                DELETE FROM documents
                WHERE source = %s
            """, (source,))

            deleted_count = cursor.rowcount
            conn.commit()

            return deleted_count

        except Exception as e:
            conn.rollback()
            print(f"Error deleting documents: {e}")
            raise
        finally:
            cursor.close()
            conn.close()

    def update_document(
        self,
        source: str,
        new_content: str,
        new_metadata: Dict[str, Any] = None
    ) -> int:
        """
        Update a document (delete old, ingest new).

        Args:
            source: Source identifier
            new_content: New content
            new_metadata: New metadata

        Returns:
            Number of new chunks created
        """
        # Delete old version
        self.delete_by_source(source)

        # Ingest new version
        return self.ingest_document(new_content, new_metadata, source)


# Global instance
document_processor = DocumentProcessor()
