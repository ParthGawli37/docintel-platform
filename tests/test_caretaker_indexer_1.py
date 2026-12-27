import asyncio
import pytest
from pathlib import Path

from docintel.indexing.indexer import IncrementalIndexer, IndexingResult

# Minimal async stubs for dependencies
class DummyRaw:
    def __init__(self, source_uri, content_hash):
        self.source_uri = source_uri
        self.metadata = type("Meta", (), {"content_hash": content_hash})

class DummyLoader:
    async def load(self, source, kb_id):
        return [DummyRaw("uri1", "hash1")]

class DummyPipeline:
    def process(self, raw):
        # Return object with same metadata
        return raw
    async def chunk(self, processed):
        # Return object with .chunks attribute
        return type("Chunked", (), {"chunks": ["chunk1", "chunk2"]})

class DummyEmbedder:
    async def embed_chunks(self, chunks):
        return chunks

class DummyVectorStore:
    async def upsert(self, kb_id, chunks):
        pass
    async def get_all_chunks(self, kb_id):
        return []
    async def delete_by_document_id(self, kb_id, doc_id):
        pass

class DummyHashRegistry:
    def __init__(self):
        self.store = {}
    async def get_hash(self, kb_id, uri):
        return self.store.get((kb_id, uri))
    async def has_changed(self, kb_id, uri, new_hash):
        old = await self.get_hash(kb_id, uri)
        return old != new_hash
    async def set_hash(self, kb_id, uri, new_hash):
        self.store[(kb_id, uri)] = new_hash

@pytest.mark.asyncio
async def test_invalidate_callback_exception_is_handled(monkeypatch):
    loader = DummyLoader()
    pipeline = DummyPipeline()
    embedder = DummyEmbedder()
    vector_store = DummyVectorStore()
    hash_registry = DummyHashRegistry()

    indexer = IncrementalIndexer(loader, pipeline, embedder, vector_store, hash_registry)

    # Register a callback that raises
    def bad_callback(kb_id: str):
        raise RuntimeError("callback failure")
    indexer.add_invalidate_callback(bad_callback)

    # The indexing should complete without propagating the exception
    result: IndexingResult = await indexer.index_source(Path("dummy"), "kb1")
    assert isinstance(result, IndexingResult)
    assert result.skipped is False
    assert result.error is None
    assert result.chunk_count == 2
