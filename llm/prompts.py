"""
Prompt Templates
Gen AI Engineer owns: All prompts and prompt engineering
"""
from typing import Dict, Any, List


class PromptTemplates:
    """
    Centralized prompt management.
    YOU design all prompts here!
    """
    
    @staticmethod
    def rag_with_memory_prompt(
        query: str,
        retrieved_docs: List[str],
        conversation_context: str = None,
        user_facts: str = None
    ) -> str:
        """
        Main RAG prompt with memory integration.
        
        Args:
            query: User's question
            retrieved_docs: Retrieved documents
            conversation_context: Recent conversation
            user_facts: Known facts about user
            
        Returns:
            Complete prompt
        """
        prompt_parts = []
        
        # System context
        prompt_parts.append("You are a helpful AI assistant with access to a knowledge base and conversation history.")
        prompt_parts.append("")
        
        # Add user facts if available
        if user_facts:
            prompt_parts.append(user_facts)
            prompt_parts.append("")
        
        # Add conversation context
        if conversation_context:
            prompt_parts.append(conversation_context)
            prompt_parts.append("")
        
        # Add retrieved knowledge
        if retrieved_docs:
            prompt_parts.append("=== Relevant Knowledge ===")
            for i, doc in enumerate(retrieved_docs, 1):
                prompt_parts.append(f"[Document {i}]")
                prompt_parts.append(doc)
                prompt_parts.append("")
        
        # Add instruction
        prompt_parts.append("=== Instructions ===")
        prompt_parts.append("Based on the above context, conversation history, and what you know about the user, please answer the following question:")
        prompt_parts.append("")
        prompt_parts.append(f"Question: {query}")
        prompt_parts.append("")
        prompt_parts.append("If you reference specific information, mention where it came from (knowledge base, previous conversation, or known facts).")
        
        return "\n".join(prompt_parts)
    
    @staticmethod
    def simple_chat_prompt(
        query: str,
        recent_messages: List[Dict[str, str]] = None
    ) -> List[Dict[str, str]]:
        """
        Simple chat prompt with conversation history.
        
        Args:
            query: User's message
            recent_messages: Recent conversation (list of {role, content})
            
        Returns:
            Messages array for OpenAI API
        """
        messages = [
            {
                "role": "system",
                "content": "You are a helpful AI assistant. Be concise and friendly."
            }
        ]
        
        # Add recent conversation
        if recent_messages:
            messages.extend(recent_messages)
        
        # Add current query
        messages.append({
            "role": "user",
            "content": query
        })
        
        return messages
    
    @staticmethod
    def summarization_prompt(conversation_text: str) -> str:
        """
        Prompt for conversation summarization.
        
        Args:
            conversation_text: Formatted conversation
            
        Returns:
            Summarization prompt
        """
        return f"""Summarize the following conversation concisely.

Conversation:
{conversation_text}

Provide:
1. A 2-3 sentence summary of the main discussion
2. Key topics discussed (max 5 topics)
3. Important conclusions or decisions (max 3)

Be factual and objective. Focus on what was actually discussed."""
    
    @staticmethod
    def entity_extraction_prompt(
        user_message: str,
        assistant_message: str
    ) -> str:
        """
        Prompt for entity extraction.
        
        Args:
            user_message: User's message
            assistant_message: Assistant's response
            
        Returns:
            Entity extraction prompt
        """
        return f"""Extract personal facts from this conversation exchange.

User: {user_message}
Assistant: {assistant_message}

Extract facts about the user in JSON format:
{{
    "facts": [
        {{
            "category": "preference|personal|work|location|hobby",
            "key": "short_name",
            "value": "actual_fact",
            "confidence": 0.0-1.0
        }}
    ]
}}

Examples:
- "I'm a teacher" → {{"category": "work", "key": "occupation", "value": "teacher", "confidence": 0.9}}
- "I love pizza" → {{"category": "preference", "key": "favorite_food", "value": "pizza", "confidence": 0.8}}

Only extract clear, stated facts. Return empty array if none found."""
    
    @staticmethod
    def follow_up_question_prompt(
        original_question: str,
        answer: str
    ) -> str:
        """
        Generate follow-up questions.
        
        Args:
            original_question: Original question asked
            answer: Answer provided
            
        Returns:
            Follow-up question generation prompt
        """
        return f"""Based on this Q&A exchange, suggest 3 relevant follow-up questions the user might want to ask.

Question: {original_question}
Answer: {answer}

Provide 3 follow-up questions that would naturally continue this conversation.
Make them specific and actionable.

Format as JSON:
{{
    "follow_ups": ["question 1", "question 2", "question 3"]
}}
"""
    
    @staticmethod
    def clarification_prompt(
        ambiguous_query: str,
        context: str = None
    ) -> str:
        """
        Ask for clarification on ambiguous queries.
        
        Args:
            ambiguous_query: Unclear question
            context: Optional context
            
        Returns:
            Clarification request prompt
        """
        prompt = f"""The user asked: "{ambiguous_query}"

This question is ambiguous or lacks context. """
        
        if context:
            prompt += f"Here's what we know:\n{context}\n\n"
        
        prompt += """Generate a friendly clarification question to understand what the user wants.

Be specific about what information you need. Make it conversational."""
        
        return prompt
    
    @staticmethod
    def system_message_with_persona(
        persona: str = "helpful assistant"
    ) -> str:
        """
        System message with customizable persona.
        
        Args:
            persona: Personality type
            
        Returns:
            System message
        """
        personas = {
            "helpful assistant": "You are a helpful AI assistant. Be friendly, concise, and informative.",
            "teacher": "You are a patient teacher. Explain things clearly with examples. Check for understanding.",
            "expert": "You are a domain expert. Provide detailed, accurate information with relevant context.",
            "casual friend": "You are a casual, friendly chatbot. Use a conversational tone and be encouraging."
        }
        
        return personas.get(persona, personas["helpful assistant"])


# Global instance
prompts = PromptTemplates()
