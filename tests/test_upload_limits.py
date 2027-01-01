"""Tests for bounded upload reads."""

from __future__ import annotations

import asyncio

import pytest

from app import _read_limited_upload
from utils.validators import ValidationError


class UnknownSizeUpload:
    size = None

    def __init__(self, content: bytes) -> None:
        self.content = content
        self.read_calls = 0

    async def read(self, size: int) -> bytes:
        self.read_calls += 1
        chunk = self.content[:size]
        self.content = self.content[size:]
        return chunk


def test_upload_without_declared_size_is_rejected_at_limit(monkeypatch):
    import app

    monkeypatch.setattr(app, "MAX_UPLOAD_SIZE_BYTES", 4)
    monkeypatch.setattr(app, "MAX_UPLOAD_SIZE_MB", 1)
    upload = UnknownSizeUpload(b"12345")

    with pytest.raises(ValidationError, match="maximum upload size"):
        asyncio.run(_read_limited_upload(upload, "notes.txt"))

    assert upload.read_calls == 1


def test_upload_under_limit_is_read_completely(monkeypatch):
    import app

    monkeypatch.setattr(app, "MAX_UPLOAD_SIZE_BYTES", 4)
    upload = UnknownSizeUpload(b"1234")

    assert asyncio.run(_read_limited_upload(upload, "notes.txt")) == b"1234"
