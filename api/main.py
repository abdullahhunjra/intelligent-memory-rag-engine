"""
FastAPI Main Application
Gen AI Engineer owns: API structure and route registration
Backend team helps with: Middleware, authentication, deployment
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.chat_routes import router as chat_router

# Create FastAPI app
app = FastAPI(
    title="RAG Memory System API",
    description="Production RAG with advanced memory management",
    version="1.0.0"
)

# CORS middleware (Backend team configures for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(chat_router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "RAG Memory System API",
        "version": "1.0.0",
        "endpoints": {
            "chat": "/chat",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "components": {
            "api": "ok",
            "database": "ok",  # Add actual checks in production
            "llm": "ok"
        }
    }


if __name__ == "__main__":
    import uvicorn
    
    print("="*70)
    print("🚀 Starting RAG Memory System API")
    print("="*70)
    print()
    print("📚 API Docs: http://localhost:8000/docs")
    print("❤️  Health: http://localhost:8000/health")
    print()
    print("="*70)
    
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
