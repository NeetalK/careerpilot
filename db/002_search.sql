-- Keyword search: a generated column with the important words of each chunk
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (content_tsv);

-- Vector search: approximate nearest neighbour index, for cosine distance
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Filtering by document
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);