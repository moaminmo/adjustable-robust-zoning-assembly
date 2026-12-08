"""Provenance-tracked retrieval client and identifier normalization utilities."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request


def normalize_bbl(value) -> str:
    """Normalize a 10-digit NYC Borough-Block-Lot (BBL) identifier."""
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError("fractional or nonfinite BBL")
        result = str(int(number))
    except (InvalidOperation, ValueError, TypeError) as error:
        raise ValueError(f"invalid BBL: {value!r}") from error
    if len(result) != 10 or result[0] not in "12345":
        raise ValueError(f"invalid BBL: {value!r}")
    return result


def write_json(path, obj) -> None:
    """Write formatted UTF-8 JSON, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


class SnapshotClient:
    """Request-keyed disk cache preserving endpoint URLs and SHA-256 digests."""

    def __init__(self, root, *, timeout: float = 45, attempts: int = 4):
        self.root = Path(root)
        self.timeout = timeout
        self.attempts = attempts

    def get(self, url: str, label: str):
        key = hashlib.sha256(url.encode()).hexdigest()[:20]
        path = self.root / f"{label}_{key}.json"
        meta = path.with_suffix(".provenance.json")
        if path.exists() or meta.exists():
            if not (path.exists() and meta.exists()):
                raise RuntimeError(f"incomplete cache entry: {path}")
            entry = json.loads(meta.read_text(encoding="utf-8"))
            payload = path.read_bytes()
            if entry["url"] != url or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"cache hash/query mismatch: {path}")
            return json.loads(payload), entry

        last_error = None
        for attempt in range(self.attempts):
            try:
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": "geopolicy-research/0.1"},
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = response.read()
                    headers = {
                        k: v
                        for k, v in response.headers.items()
                        if k.lower() in ("etag", "last-modified", "content-type")
                    }
                obj = json.loads(payload)
                if isinstance(obj, dict) and ("error" in obj or obj.get("errorCode")):
                    raise RuntimeError(f"source returned an error: {obj}")
                break
            except (urllib.error.URLError, TimeoutError) as error:
                last_error = error
                if isinstance(error, urllib.error.HTTPError) and error.code not in (
                    429,
                    500,
                    502,
                    503,
                    504,
                ):
                    raise
                if attempt == self.attempts - 1:
                    raise
                time.sleep(2**attempt)
        else:
            raise RuntimeError(str(last_error))

        self.root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        entry = {
            "url": url,
            "file": path.name,
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
            "headers": headers,
        }
        write_json(meta, entry)
        return obj, entry

    def socrata(self, dataset: str, query: dict, label: str):
        url = f"https://data.cityofnewyork.us/resource/{dataset}.json?" + urllib.parse.urlencode(
            query
        )
        rows, entry = self.get(url, label)
        if not isinstance(rows, list):
            raise RuntimeError("expected row array")
        if "$limit" in query and len(rows) >= int(query["$limit"]):
            raise RuntimeError("possible truncated response; implement pagination before using")
        return rows, entry

    def parallel(self, jobs):
        with ThreadPoolExecutor(max_workers=3) as pool:
            return list(pool.map(lambda job: self.socrata(*job), jobs))
