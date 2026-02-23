"""
Database Connection Management
Centralized database connection handling with pgvector support.
"""
import psycopg
from psycopg.rows import dict_row
from pgvector.psycopg import register_vector
from contextlib import contextmanager
from config.settings import settings
from typing import Optional
import json


class DatabaseConnection:
    """
    Centralized database connection manager.
    """

    def __init__(self, database_url: str = None):
        self.database_url = database_url or settings.database_url

    def get_connection(self):
        """
        Get a new database connection with pgvector registered.

        Returns:
            psycopg connection with pgvector support
        """
        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    @contextmanager
    def get_cursor(self, dict_cursor: bool = False):
        """
        Context manager for database cursor.

        Args:
            dict_cursor: If True, return results as dictionaries

        Yields:
            Database cursor
        """
        conn = self.get_connection()

        try:
            if dict_cursor:
                cursor = conn.cursor(row_factory=dict_row)
            else:
                cursor = conn.cursor()
            yield cursor
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cursor.close()
            conn.close()


# Global database instance
db = DatabaseConnection()


def get_db_connection():
    """
    Get database connection with pgvector registered.
    Compatibility function for existing code.
    """
    return db.get_connection()
