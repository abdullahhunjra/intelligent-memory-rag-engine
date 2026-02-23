#!/usr/bin/env python3
"""
RAG Memory System - Setup Verification Script
Run this script to verify your setup is complete and working.

Usage:
    python test_setup.py
    uv run python test_setup.py
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def print_header(title: str):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_status(check: str, passed: bool, message: str = ""):
    """Print check status."""
    status = "[PASS]" if passed else "[FAIL]"
    print(f"{status} {check}")
    if message:
        print(f"       {message}")


def check_environment():
    """Check environment variables."""
    print_header("1. ENVIRONMENT VARIABLES")

    from dotenv import load_dotenv
    load_dotenv()

    required_vars = [
        ("DATABASE_URL", "Supabase PostgreSQL connection string"),
        ("OPENAI_API_KEY", "OpenAI API key"),
        ("LANGFUSE_PUBLIC_KEY", "LangFuse public key"),
        ("LANGFUSE_SECRET_KEY", "LangFuse secret key"),
    ]

    all_present = True
    for var, description in required_vars:
        value = os.environ.get(var)
        if value and not value.startswith("sk-your") and not value.startswith("pk-lf-your"):
            print_status(var, True, f"{description} - Set")
        else:
            print_status(var, False, f"{description} - MISSING or placeholder")
            all_present = False

    return all_present


def check_imports():
    """Check all required imports work."""
    print_header("2. PACKAGE IMPORTS")

    packages = [
        ("fastapi", "FastAPI web framework"),
        ("uvicorn", "ASGI server"),
        ("pydantic", "Data validation"),
        ("pydantic_settings", "Settings management"),
        ("psycopg", "PostgreSQL driver (v3)"),
        ("pgvector.psycopg", "Vector extension"),
        ("openai", "OpenAI SDK"),
        ("langfuse", "Observability"),
    ]

    all_imported = True
    for package, description in packages:
        try:
            __import__(package)
            print_status(package, True, description)
        except ImportError as e:
            print_status(package, False, f"{description} - {e}")
            all_imported = False

    return all_imported


def check_database():
    """Check database connection."""
    print_header("3. DATABASE CONNECTION")

    try:
        from config.settings import settings
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(settings.database_url)
        register_vector(conn)
        cursor = conn.cursor()

        # Check pgvector extension
        cursor.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        pgvector_exists = cursor.fetchone() is not None
        print_status("pgvector extension", pgvector_exists,
                    "Required for semantic search" if not pgvector_exists else "")

        # Check tables exist
        tables = ['messages', 'conversation_summaries', 'extracted_entities', 'documents']
        all_tables_exist = True

        for table in tables:
            cursor.execute(f"SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = '{table}')")
            exists = cursor.fetchone()[0]
            print_status(f"Table: {table}", exists)
            if not exists:
                all_tables_exist = False

        cursor.close()
        conn.close()

        if not all_tables_exist:
            print("\n       Run database/schema.sql in Supabase SQL Editor to create tables.")

        return pgvector_exists and all_tables_exist

    except Exception as e:
        print_status("Database connection", False, str(e))
        return False


def check_openai():
    """Check OpenAI API connection."""
    print_header("4. OPENAI API")

    try:
        from config.settings import settings
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)

        # Test embedding generation
        response = client.embeddings.create(
            input="test",
            model=settings.embedding_model
        )
        embedding_dim = len(response.data[0].embedding)
        print_status("Embedding API", True, f"Model: {settings.embedding_model}, Dimensions: {embedding_dim}")

        # Test chat completion (minimal)
        response = client.chat.completions.create(
            model=settings.chat_model,
            messages=[{"role": "user", "content": "Say 'OK' only"}],
            max_tokens=5
        )
        print_status("Chat API", True, f"Model: {settings.chat_model}")

        return True

    except Exception as e:
        print_status("OpenAI API", False, str(e))
        return False


def check_langfuse():
    """Check LangFuse connection."""
    print_header("5. LANGFUSE OBSERVABILITY")

    try:
        from langfuse import Langfuse
        from config.settings import settings

        client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host
        )

        # Test auth
        client.auth_check()
        print_status("LangFuse connection", True, f"Host: {settings.langfuse_host}")

        client.shutdown()
        return True

    except Exception as e:
        print_status("LangFuse connection", False, str(e))
        print("       LangFuse is optional - the system works without it.")
        return True  # Non-critical, return True to continue


def check_modules():
    """Check project modules load correctly."""
    print_header("6. PROJECT MODULES")

    modules = [
        ("config.settings", "Settings"),
        ("utils.embeddings", "Embeddings"),
        ("memory.storage", "Memory storage"),
        ("memory.retrieval", "Memory retrieval"),
        ("memory.entity_extraction", "Entity extraction"),
        ("rag.chain", "RAG chain"),
        ("rag.retriever", "Document retriever"),
        ("api.main", "FastAPI app"),
    ]

    all_loaded = True
    for module, description in modules:
        try:
            __import__(module)
            print_status(module, True, description)
        except Exception as e:
            print_status(module, False, f"{description} - {e}")
            all_loaded = False

    return all_loaded


def test_memory_flow():
    """Test the complete memory flow."""
    print_header("7. MEMORY FLOW TEST")

    try:
        from memory.storage import memory_storage
        from memory.retrieval import memory_retrieval

        test_user = "test_setup_user"
        test_session = "test_setup_session"

        # Save a test message
        msg_id = memory_storage.save_message(
            user_id=test_user,
            session_id=test_session,
            role="user",
            content="This is a test message for setup verification."
        )
        print_status("Save message", True, f"Message ID: {msg_id}")

        # Retrieve via semantic search
        results = memory_retrieval.semantic_search(
            user_id=test_user,
            query="setup verification test",
            limit=1
        )
        print_status("Semantic search", len(results) > 0,
                    f"Found {len(results)} results")

        # Clean up test data
        deleted = memory_storage.delete_session(test_session)
        print_status("Cleanup", True, f"Deleted {deleted} test messages")

        return True

    except Exception as e:
        print_status("Memory flow", False, str(e))
        return False


def test_rag_chain():
    """Test the RAG chain."""
    print_header("8. RAG CHAIN TEST")

    try:
        from rag.chain import rag_chain

        test_user = "test_rag_user"
        test_session = "test_rag_session"

        result = rag_chain.query(
            user_id=test_user,
            session_id=test_session,
            question="What is 2 + 2?",
            use_memory=True,
            use_rag=False  # Skip document retrieval for this test
        )

        has_answer = 'answer' in result and len(result['answer']) > 0
        print_status("RAG query", has_answer, f"Answer length: {len(result.get('answer', ''))}")

        # Clean up
        from memory.storage import memory_storage
        memory_storage.delete_session(test_session)

        return has_answer

    except Exception as e:
        print_status("RAG chain", False, str(e))
        return False


def print_summary(results: dict):
    """Print test summary."""
    print_header("SUMMARY")

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    print(f"\nPassed: {passed}/{total} checks")
    print()

    if all(results.values()):
        print("All checks passed! Your system is ready to use.")
        print("\nTo start the API server:")
        print("    uv run uvicorn api.main:app --reload")
        print("\nAPI Documentation:")
        print("    http://localhost:8000/docs")
    else:
        print("Some checks failed. Please fix the issues above.")
        print("\nCommon fixes:")
        print("  1. Copy .env.example to .env and fill in your API keys")
        print("  2. Run database/schema.sql in Supabase SQL Editor")
        print("  3. Install dependencies: uv sync")


def main():
    """Run all setup checks."""
    print("\n" + "=" * 60)
    print("  RAG MEMORY SYSTEM - SETUP VERIFICATION")
    print("=" * 60)

    results = {}

    # Run checks in order
    results['environment'] = check_environment()

    if results['environment']:
        results['imports'] = check_imports()

        if results['imports']:
            results['database'] = check_database()
            results['openai'] = check_openai()
            results['langfuse'] = check_langfuse()
            results['modules'] = check_modules()

            if results['database'] and results['openai']:
                results['memory_flow'] = test_memory_flow()
                results['rag_chain'] = test_rag_chain()

    print_summary(results)

    # Return exit code
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
