import hashlib
import pytest
from geopolicy.data import normalize_bbl, SnapshotClient, write_json


@pytest.mark.parametrize("value", ["3018007501.00000000", 3018007501, "3.018007501E9"])
def test_exact_bbl_normalization(value):
    assert normalize_bbl(value) == "3018007501"


@pytest.mark.parametrize("value", [None, "nan", "inf", "3018007501.5", "999", "0018007501"])
def test_bad_bbl_rejected(value):
    with pytest.raises(ValueError):
        normalize_bbl(value)


def test_cached_snapshot_integrity(tmp_path):
    url = "https://example.invalid/research-data"
    key = hashlib.sha256(url.encode()).hexdigest()[:20]
    path = tmp_path / f"sample_{key}.json"
    payload = b'[{"value": 7}]'
    path.write_bytes(payload)
    write_json(
        path.with_suffix(".provenance.json"),
        {"url": url, "sha256": hashlib.sha256(payload).hexdigest()},
    )
    client = SnapshotClient(tmp_path)
    assert client.get(url, "sample")[0] == [{"value": 7}]
    path.write_bytes(b'[{"value": 8}]')
    with pytest.raises(RuntimeError, match="mismatch"):
        client.get(url, "sample")


def test_incomplete_cache_is_not_silently_replaced(tmp_path):
    url = "https://example.invalid/research-data"
    key = hashlib.sha256(url.encode()).hexdigest()[:20]
    (tmp_path / f"sample_{key}.json").write_text("[]")
    with pytest.raises(RuntimeError, match="incomplete"):
        SnapshotClient(tmp_path).get(url, "sample")
