-- RAG Memory System Database Schema
-- Run this in your Supabase SQL editor

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- =============================================================================
-- MESSAGES TABLE - Conversation history with embeddings
-- =============================================================================
CREATE TABLE IF NOT EXISTS messages (
    id BIGSERIAL PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    session_id VARCHAR(255) NOT NULL,
    role VARCHAR(20) NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    embedding VECTOR(1536),  -- OpenAI ada-002 embeddings
    metadata JSONB DEFAULT '{}',
    timestamp TIMESTAMP DEFAULT NOW()
);

-- Indexes for fast retrieval
CREATE INDEX idx_messages_user ON messages(user_id);
CREATE INDEX idx_messages_session ON messages(session_id);
CREATE INDEX idx_messages_timestamp ON messages(timestamp DESC);

-- Vector similarity index (CRITICAL for semantic search)
CREATE INDEX idx_messages_embedding ON messages 
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- Full-text search index (backup for keyword search)
CREATE INDEX idx_messages_content_fts ON messages 
USING gin(to_tsvector('english', content));


-- =============================================================================
-- CONVERSATION SUMMARIES TABLE - Compressed conversation history
-- =============================================================================
CREATE TABLE IF NOT EXISTS conversation_summaries (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    session_id VARCHAR(255) NOT NULL UNIQUE,
    summary TEXT NOT NULL,
    summary_embedding VECTOR(1536),
    topics TEXT[],  -- Array of topics discussed
    key_entities TEXT[],  -- Important entities mentioned
    message_count INTEGER,
    start_time TIMESTAMP,
    end_time TIMESTAMP,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_summaries_user ON conversation_summaries(user_id);
CREATE INDEX idx_summaries_time ON conversation_summaries(end_time DESC);
CREATE INDEX idx_summaries_embedding ON conversation_summaries 
USING ivfflat (summary_embedding vector_cosine_ops);


-- =============================================================================
-- EXTRACTED ENTITIES TABLE - Facts about users
-- =============================================================================
CREATE TABLE IF NOT EXISTS extracted_entities (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    entity_type VARCHAR(100),  -- 'preference', 'personal', 'work', 'location', 'hobby'
    entity_name VARCHAR(255) NOT NULL,  -- 'favorite_color', 'occupation', etc.
    entity_value TEXT NOT NULL,  -- 'blue', 'teacher', etc.
    confidence FLOAT CHECK (confidence >= 0 AND confidence <= 1),
    source_message_id BIGINT REFERENCES messages(id) ON DELETE SET NULL,
    mention_count INTEGER DEFAULT 1,
    first_mentioned TIMESTAMP DEFAULT NOW(),
    last_mentioned TIMESTAMP DEFAULT NOW(),
    
    -- Unique constraint: one entity per user
    CONSTRAINT unique_user_entity UNIQUE (user_id, entity_name)
);

CREATE INDEX idx_entities_user ON extracted_entities(user_id);
CREATE INDEX idx_entities_type ON extracted_entities(entity_type);
CREATE INDEX idx_entities_confidence ON extracted_entities(confidence DESC);


-- =============================================================================
-- DOCUMENTS TABLE - RAG knowledge base
-- =============================================================================
CREATE TABLE IF NOT EXISTS documents (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding VECTOR(1536),
    metadata JSONB DEFAULT '{}',
    source VARCHAR(255),  -- File name, URL, etc.
    chunk_index INTEGER,  -- Position in original document
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_documents_source ON documents(source);
CREATE INDEX idx_documents_embedding ON documents 
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- Full-text search for documents
CREATE INDEX idx_documents_content_fts ON documents 
USING gin(to_tsvector('english', content));


-- =============================================================================
-- HELPER FUNCTIONS
-- =============================================================================

-- Function to clean old messages (run periodically)
CREATE OR REPLACE FUNCTION cleanup_old_messages(days_to_keep INTEGER DEFAULT 90)
RETURNS INTEGER AS $$
DECLARE
    deleted_count INTEGER;
BEGIN
    DELETE FROM messages 
    WHERE timestamp < NOW() - (days_to_keep || ' days')::INTERVAL
    AND session_id IN (
        SELECT session_id FROM conversation_summaries
    );
    
    GET DIAGNOSTICS deleted_count = ROW_COUNT;
    RETURN deleted_count;
END;
$$ LANGUAGE plpgsql;

-- Function to get user statistics
CREATE OR REPLACE FUNCTION get_user_stats(p_user_id VARCHAR)
RETURNS TABLE (
    total_messages BIGINT,
    total_sessions BIGINT,
    known_facts INTEGER,
    first_interaction TIMESTAMP,
    last_interaction TIMESTAMP
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        COUNT(*) as total_messages,
        COUNT(DISTINCT session_id) as total_sessions,
        (SELECT COUNT(*) FROM extracted_entities WHERE user_id = p_user_id) as known_facts,
        MIN(timestamp) as first_interaction,
        MAX(timestamp) as last_interaction
    FROM messages
    WHERE user_id = p_user_id;
END;
$$ LANGUAGE plpgsql;
