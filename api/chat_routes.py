"""
Chat API Routes
Gen AI Engineer owns: Chat endpoint logic and RAG integration
Backend team helps with: Authentication, rate limiting, error handling
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
import uuid
from rag.chain import rag_chain
from observability.langfuse_config import langfuse_obs

router = APIRouter(prefix="/chat", tags=["chat"])


# Request/Response Models
class ChatRequest(BaseModel):
    """Chat request model."""
    message: str = Field(..., min_length=1, max_length=10000)
    user_id: str = Field(..., min_length=1, max_length=255)
    session_id: Optional[str] = Field(None, max_length=255)
    use_memory: bool = True
    use_rag: bool = True
    metadata: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    """Chat response model."""
    answer: str
    session_id: str
    sources: Dict[str, Any]


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint with RAG and memory.

    YOU own this logic!
    """
    # Generate session ID if not provided
    session_id = request.session_id or str(uuid.uuid4())

    # Create LangFuse trace for observability
    trace = langfuse_obs.create_trace(
        name="chat_request",
        user_id=request.user_id,
        session_id=session_id,
        metadata=request.metadata,
        tags=["chat", "api"]
    )

    try:
        # Log the input
        langfuse_obs.log_span(
            trace,
            name="user_input",
            input_data={"message": request.message, "use_memory": request.use_memory, "use_rag": request.use_rag}
        )

        # Query with RAG chain
        result = rag_chain.query(
            user_id=request.user_id,
            session_id=session_id,
            question=request.message,
            use_memory=request.use_memory,
            use_rag=request.use_rag
        )

        # Log the output
        langfuse_obs.log_span(
            trace,
            name="rag_response",
            output_data={"answer_length": len(result['answer']), "sources": result['sources']}
        )

        # Flush LangFuse
        langfuse_obs.flush()

        return ChatResponse(
            answer=result['answer'],
            session_id=result['session_id'],
            sources=result['sources']
        )

    except Exception as e:
        # Log error to LangFuse
        langfuse_obs.log_span(
            trace,
            name="error",
            metadata={"error": str(e), "error_type": type(e).__name__}
        )
        langfuse_obs.flush()

        print(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/simple")
async def simple_chat(request: ChatRequest):
    """
    Simple chat without RAG (just conversation memory).
    """
    session_id = request.session_id or str(uuid.uuid4())

    # Create LangFuse trace
    trace = langfuse_obs.create_trace(
        name="simple_chat_request",
        user_id=request.user_id,
        session_id=session_id,
        tags=["chat", "simple"]
    )

    try:
        answer = rag_chain.simple_chat(
            user_id=request.user_id,
            session_id=session_id,
            message=request.message
        )

        langfuse_obs.flush()

        return {
            "answer": answer,
            "session_id": session_id
        }

    except Exception as e:
        langfuse_obs.log_span(
            trace,
            name="error",
            metadata={"error": str(e)}
        )
        langfuse_obs.flush()

        print(f"Simple chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history/{session_id}")
async def get_chat_history(session_id: str, limit: int = 20):
    """
    Get conversation history for a session.
    """
    try:
        from memory.storage import memory_storage
        messages = memory_storage.get_conversation_history(session_id, limit=limit)
        return {"session_id": session_id, "messages": messages}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions/{user_id}")
async def get_user_sessions(user_id: str, limit: int = 10):
    """
    Get recent sessions for a user.
    """
    try:
        from memory.storage import memory_storage
        sessions = memory_storage.get_user_sessions(user_id, limit=limit)
        return {"user_id": user_id, "sessions": sessions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/entities/{user_id}")
async def get_user_entities(user_id: str):
    """
    Get extracted entities (facts) for a user.
    """
    try:
        from memory.entity_extraction import entity_extractor
        entities = entity_extractor.get_user_entities(user_id)
        return {"user_id": user_id, "entities": entities}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
