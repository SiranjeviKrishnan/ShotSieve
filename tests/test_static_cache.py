"""/static always revalidates and index.html carries versioned script/css URLs."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from shotsieve.config import Settings
from shotsieve.server.app import create_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SHOTSIEVE_DATA_DIR", str(tmp_path / "data"))
    with TestClient(create_app(Settings(), default_folder=tmp_path)) as c:
        yield c


def test_static_is_no_cache_and_revalidates(client):
    r = client.get("/static/app.js")
    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-cache"
    etag = r.headers["etag"]
    r2 = client.get("/static/app.js", headers={"If-None-Match": etag})
    assert r2.status_code == 304


def test_index_versions_static_urls(client):
    r = client.get("/")
    assert r.headers["cache-control"] == "no-cache"
    refs = re.findall(r'(?:src|href)="(/static/[^"]+\.(?:js|css))([^"]*)"', r.text)
    assert refs and all(re.fullmatch(r"\?v=[0-9a-f]{10}", q) for _, q in refs)
    url = next(p + q for p, q in refs if p.endswith("app.js"))
    got = client.get(url)
    assert got.status_code == 200
    assert "javascript" in got.headers["content-type"]
    css = next(p + q for p, q in refs if p.endswith(".css"))
    assert "text/css" in client.get(css).headers["content-type"]
