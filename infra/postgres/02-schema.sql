-- =========================================
-- 1. Schema
-- =========================================
BEGIN;

-- Spring Boot
CREATE SCHEMA IF NOT EXISTS app;
-- Fast API
CREATE SCHEMA IF NOT EXISTS ai;

-- =========================================
-- 2. Documents
-- =========================================
CREATE TABLE IF NOT EXISTS app.documents (

    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    document_id TEXT NOT NULL UNIQUE,

    title TEXT NOT NULL,

    publisher TEXT,

    published_date DATE,

    source_url TEXT NOT NULL,

    file_name TEXT NOT NULL,

    page_count INTEGER NOT NULL
        CHECK (page_count > 0),

    license TEXT,

    downloaded_at TIMESTAMPTZ,

    file_hash TEXT,

    created_at TIMESTAMPTZ NOT NULL
        DEFAULT CURRENT_TIMESTAMP
);

-- =========================================
-- 3. Document Chunks
-- =========================================
CREATE TABLE IF NOT EXISTS ai.document_chunks (

    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    document_uuid UUID NOT NULL
        REFERENCES app.documents(id)
        ON DELETE CASCADE,

    chunk_id TEXT NOT NULL UNIQUE,

    page_number INTEGER NOT NULL
        CHECK (page_number > 0),

    start_offset INTEGER NOT NULL
        CHECK (start_offset >= 0),

    end_offset INTEGER NOT NULL,

    content TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL
        DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT chk_chunk_offsets
        CHECK (end_offset > start_offset),

    CONSTRAINT chk_chunk_content
        CHECK (content ~ '[^[:space:]]'),

    CONSTRAINT chk_chunk_length
        CHECK (
            char_length(content) =
            end_offset - start_offset
        )
);

-- =========================================
-- 4. Document Embeddings
-- =========================================
CREATE TABLE IF NOT EXISTS ai.document_embeddings (

    chunk_uuid UUID NOT NULL
        REFERENCES ai.document_chunks(id)
        ON DELETE CASCADE,

    model_name TEXT NOT NULL,

    model_version TEXT NOT NULL,

    embedding_index INTEGER NOT NULL
        CHECK (embedding_index >= 0),

    embedding VECTOR(384) NOT NULL,

    created_at TIMESTAMPTZ NOT NULL
        DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (
        chunk_uuid,
        model_name,
        model_version
    ),

    CONSTRAINT chk_embedding_norm
        CHECK (
            abs(vector_norm(embedding) - 1)
            <= 1e-5
        )
);

-- =========================================
-- 5. Indexes
-- =========================================
CREATE INDEX IF NOT EXISTS idx_chunks_document_page
ON ai.document_chunks (
    document_uuid,
    page_number
);

CREATE INDEX IF NOT EXISTS idx_embeddings_model
ON ai.document_embeddings (
    model_name,
    model_version
);


-- =========================================
-- 6. Commit
-- =========================================
COMMIT;
