import pytest
import asyncio
from pathlib import Path

from src.docintel.ingestion.loaders.base import LoaderPlugin, registry

class DummyPdfLoader(LoaderPlugin):
    supported_extensions = (".pdf",)
    handles_urls = False

    async def load(self, source: str | Path, knowledge_base_id: str):
        return []

# Register the dummy loader for the test
registry.register(DummyPdfLoader())

def test_url_not_misidentified_as_file_path():
    # A URL that ends with a supported extension should NOT be handled by a loader that doesn't handle URLs.
    with pytest.raises(ValueError) as exc:
        registry.resolve("http://example.com/document.pdf")
    assert "No registered loader can handle source" in str(exc.value)

def test_regular_file_is_handled():
    # A normal file path with a supported extension should be resolved correctly.
    loader = registry.resolve(Path("/tmp/sample.pdf"))
    assert isinstance(loader, DummyPdfLoader)
