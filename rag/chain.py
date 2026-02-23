"""
RAG Chain
Gen AI Engineer owns: RAG architecture and integration with memory
"""
from typing import List, Dict, Any, Optional
from memory.storage import memory_storage
from memory.retrieval import memory_retrieval
from memory.entity_extraction import entity_extractor
from rag.retriever import DocumentRetriever
from llm.client import llm_client
from llm.prompts import prompts


class RAGChain:
    """
    Complete RAG chain with memory integration.
    YOU design how RAG and memory work together!
    """
    
    def __init__(self):
        self.doc_retriever = DocumentRetriever()
    
    def query(
        self,
        user_id: str,
        session_id: str,
        question: str,
        use_memory: bool = True,
        use_rag: bool = True
    ) -> Dict[str, Any]:
        """
        Complete RAG query with memory.
        
        This is the MAIN method for chatting with memory!
        
        Args:
            user_id: User identifier
            session_id: Session identifier
            question: User's question
            use_memory: Whether to use conversation memory
            use_rag: Whether to use knowledge base RAG
            
        Returns:
            Complete response with answer and sources
        """
        # Save user message
        user_msg_id = memory_storage.save_message(
            user_id=user_id,
            session_id=session_id,
            role="user",
            content=question
        )
        
        # ==================================================================
        # STEP 1: Retrieve from memory (if enabled)
        # ==================================================================
        memory_context = None
        user_facts = None
        
        if use_memory:
            # Get full memory context
            context = memory_retrieval.build_context_for_llm(
                user_id=user_id,
                current_query=question,
                session_id=session_id
            )
            
            # Format for prompt
            memory_context = memory_retrieval.format_context_for_prompt(context)
            
            # Get known facts about user
            user_facts = entity_extractor.get_entity_context(user_id)
        
        # ==================================================================
        # STEP 2: Retrieve from knowledge base (if enabled)
        # ==================================================================
        retrieved_docs = []
        doc_sources = []
        
        if use_rag:
            rag_results = self.doc_retriever.retrieve(question, k=3)
            retrieved_docs = [r['content'] for r in rag_results]
            doc_sources = [r['metadata'] for r in rag_results]
        
        # ==================================================================
        # STEP 3: Build prompt with all context
        # ==================================================================
        prompt = prompts.rag_with_memory_prompt(
            query=question,
            retrieved_docs=retrieved_docs,
            conversation_context=memory_context,
            user_facts=user_facts
        )
        
        # ==================================================================
        # STEP 4: Generate answer
        # ==================================================================
        answer = llm_client.generate(prompt)
        
        # ==================================================================
        # STEP 5: Save assistant response
        # ==================================================================
        memory_storage.save_message(
            user_id=user_id,
            session_id=session_id,
            role="assistant",
            content=answer
        )
        
        # ==================================================================
        # STEP 6: Extract entities (async in production)
        # ==================================================================
        try:
            entity_extractor.process_conversation_exchange(
                user_id=user_id,
                user_message=question,
                assistant_message=answer,
                user_message_id=user_msg_id
            )
        except Exception as e:
            print(f"Entity extraction failed: {e}")
            # Don't fail the whole request
        
        # ==================================================================
        # STEP 7: Return complete response
        # ==================================================================
        return {
            'answer': answer,
            'sources': {
                'documents': doc_sources if use_rag else [],
                'memory_used': use_memory,
                'rag_used': use_rag
            },
            'session_id': session_id
        }
    
    def query_streaming(
        self,
        user_id: str,
        session_id: str,
        question: str,
        use_memory: bool = True,
        use_rag: bool = True
    ):
        """
        RAG query with streaming response.
        
        Args:
            user_id: User identifier
            session_id: Session identifier
            question: User's question
            use_memory: Whether to use conversation memory
            use_rag: Whether to use knowledge base RAG
            
        Yields:
            Text chunks as they're generated
        """
        # Save user message
        user_msg_id = memory_storage.save_message(
            user_id=user_id,
            session_id=session_id,
            role="user",
            content=question
        )
        
        # Build context
        memory_context = None
        user_facts = None
        
        if use_memory:
            context = memory_retrieval.build_context_for_llm(
                user_id=user_id,
                current_query=question,
                session_id=session_id
            )
            memory_context = memory_retrieval.format_context_for_prompt(context)
            user_facts = entity_extractor.get_entity_context(user_id)
        
        retrieved_docs = []
        if use_rag:
            rag_results = self.doc_retriever.retrieve(question, k=3)
            retrieved_docs = [r['content'] for r in rag_results]
        
        # Build prompt
        prompt = prompts.rag_with_memory_prompt(
            query=question,
            retrieved_docs=retrieved_docs,
            conversation_context=memory_context,
            user_facts=user_facts
        )
        
        # Stream response
        full_answer = ""
        for chunk in llm_client.generate_streaming(prompt):
            full_answer += chunk
            yield chunk
        
        # Save complete response
        memory_storage.save_message(
            user_id=user_id,
            session_id=session_id,
            role="assistant",
            content=full_answer
        )
    
    def simple_chat(
        self,
        user_id: str,
        session_id: str,
        message: str
    ) -> str:
        """
        Simple chat without RAG, just memory.

        Args:
            user_id: User identifier
            session_id: Session identifier
            message: User's message

        Returns:
            Assistant's response
        """
        # Get recent conversation
        recent_context = memory_retrieval.get_recent_context(session_id, limit=10)

        # Convert to OpenAI message format (only role and content)
        recent_messages = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in recent_context
        ]

        # Format for OpenAI API
        messages = prompts.simple_chat_prompt(message, recent_messages)

        # Generate response
        answer = llm_client.generate_with_history(messages)

        # Save both messages
        memory_storage.save_message(user_id, session_id, "user", message)
        memory_storage.save_message(user_id, session_id, "assistant", answer)

        return answer


# Global instance
rag_chain = RAGChain()
