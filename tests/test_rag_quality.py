"""
RAG Quality Tests
Gen AI Engineer owns: Testing RAG and memory quality
"""
import pytest
from memory.storage import memory_storage
from memory.retrieval import memory_retrieval
from rag.chain import rag_chain
from utils.embeddings import get_embedding, cosine_similarity


class TestMemoryRetrieval:
    """Test memory retrieval functionality."""
    
    def test_semantic_search(self):
        """Test semantic search finds similar messages."""
        user_id = "test_user_001"
        session_id = "test_session_001"
        
        # Save test messages
        memory_storage.save_message(
            user_id, session_id, "user",
            "I love machine learning and AI"
        )
        
        memory_storage.save_message(
            user_id, session_id, "user",
            "Python is my favorite programming language"
        )
        
        # Search for related concept
        results = memory_retrieval.semantic_search(
            user_id,
            "Tell me about artificial intelligence",
            limit=5
        )
        
        assert len(results) > 0
        assert "machine learning" in results[0]['content'].lower() or \
               "ai" in results[0]['content'].lower()
    
    def test_context_building(self):
        """Test context building for LLM."""
        user_id = "test_user_002"
        session_id = "test_session_002"
        
        # Save conversation
        memory_storage.save_message(
            user_id, session_id, "user", "What is RAG?"
        )
        memory_storage.save_message(
            user_id, session_id, "assistant",
            "RAG stands for Retrieval-Augmented Generation..."
        )
        
        # Build context
        context = memory_retrieval.build_context_for_llm(
            user_id=user_id,
            current_query="Can you explain more about RAG?",
            session_id=session_id
        )
        
        assert 'recent_messages' in context
        assert 'relevant_past' in context
        assert len(context['recent_messages']) > 0


class TestEmbeddings:
    """Test embedding functionality."""
    
    def test_embedding_generation(self):
        """Test embedding generation."""
        text = "This is a test sentence"
        embedding = get_embedding(text)
        
        assert len(embedding) == 1536  # OpenAI ada-002 dimension
        assert all(isinstance(x, float) for x in embedding)
    
    def test_similarity_computation(self):
        """Test cosine similarity."""
        emb1 = get_embedding("machine learning is great")
        emb2 = get_embedding("AI and ML are amazing")
        emb3 = get_embedding("I love pizza")
        
        # Similar texts should have high similarity
        sim_12 = cosine_similarity(emb1, emb2)
        sim_13 = cosine_similarity(emb1, emb3)
        
        assert sim_12 > sim_13  # ML texts more similar than ML and pizza
        assert 0 <= sim_12 <= 1
        assert 0 <= sim_13 <= 1


class TestRAGChain:
    """Test complete RAG chain."""
    
    def test_query_with_memory(self):
        """Test RAG query with memory integration."""
        user_id = "test_user_003"
        session_id = "test_session_003"
        
        # First query
        result1 = rag_chain.query(
            user_id=user_id,
            session_id=session_id,
            question="What is Python?",
            use_memory=True,
            use_rag=False  # Just memory for this test
        )
        
        assert 'answer' in result1
        assert 'session_id' in result1
        assert result1['session_id'] == session_id
        
        # Follow-up query (should use memory)
        result2 = rag_chain.query(
            user_id=user_id,
            session_id=session_id,
            question="Can you tell me more about it?",
            use_memory=True,
            use_rag=False
        )
        
        assert 'answer' in result2
        # Should have context from previous message
    
    def test_simple_chat(self):
        """Test simple chat without RAG."""
        user_id = "test_user_004"
        session_id = "test_session_004"
        
        answer = rag_chain.simple_chat(
            user_id=user_id,
            session_id=session_id,
            message="Hello, how are you?"
        )
        
        assert isinstance(answer, str)
        assert len(answer) > 0


class TestRAGQuality:
    """Test RAG output quality."""
    
    def test_answer_relevance(self):
        """Test that answers are relevant to questions."""
        # This is a placeholder - in production, use proper evaluation metrics
        user_id = "test_user_005"
        session_id = "test_session_005"
        
        question = "What is the capital of France?"
        
        result = rag_chain.query(
            user_id=user_id,
            session_id=session_id,
            question=question,
            use_memory=False,
            use_rag=False
        )
        
        # Basic check - should contain relevant keywords
        answer_lower = result['answer'].lower()
        assert 'paris' in answer_lower or 'france' in answer_lower
    
    def test_memory_persistence(self):
        """Test that memory persists across queries."""
        user_id = "test_user_006"
        session_id = "test_session_006"
        
        # Tell the system something
        rag_chain.query(
            user_id=user_id,
            session_id=session_id,
            question="My name is John",
            use_memory=True,
            use_rag=False
        )
        
        # Ask about it later
        result = rag_chain.query(
            user_id=user_id,
            session_id=session_id,
            question="What is my name?",
            use_memory=True,
            use_rag=False
        )
        
        # Should remember the name
        assert 'john' in result['answer'].lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
