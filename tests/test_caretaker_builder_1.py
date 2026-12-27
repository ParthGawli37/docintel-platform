from src.docintel.citations.builder import DefaultCitationBuilder


class DummyMetadata:
    def __init__(self, source_uri="uri", title="title"):
        self.source_uri = source_uri
        self.title = title


class DummyChunk:
    def __init__(self, content, chunk_id="1", document_id="10", metadata=None):
        self.content = content
        self.id = chunk_id
        self.document_id = document_id
        self.metadata = metadata or DummyMetadata()


class DummySearchResult:
    def __init__(self, chunk, score=0.5, rerank_score=None):
        self.chunk = chunk
        self.score = score
        self.rerank_score = rerank_score


def test_builder_preserves_leading_whitespace():
    chunk = DummyChunk(content="  hello world", chunk_id="1", document_id="10")
    result = DummySearchResult(chunk=chunk)
    builder = DefaultCitationBuilder(excerpt_length=5)
    citations = builder.build([result])
    assert len(citations) == 1
    assert citations[0].excerpt == "  hel..."
