"""Bounded HTTP artifact cache. Only managed blobs are eligible for eviction.

The SQLite index tracks request URLs, content hashes, access times and pins.
Scenes copy their required products outside this disposable download cache.
"""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import urllib.request
import urllib.error


def fetch_bytes(url, max_bytes=32 * 1024**2):
    """Bounded retrying GET without caching expiring URLs or service responses."""
    if max_bytes <= 0:raise ValueError("Download limit must be positive")
    request = urllib.request.Request(url, headers={'User-Agent': 'TruthTracks/0.1 bounded geospatial acquisition'})
    limit = max_bytes
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read(limit + 1)
                if len(payload) > limit:
                    raise ValueError('Download exceeds per-request size limit')
                metadata = {'fetched_unix_s': time.time(), 'content_type': response.headers.get('Content-Type'), 'etag': response.headers.get('ETag')}
            break
        except (urllib.error.URLError, TimeoutError) as error:
            # Only idempotent GETs are issued here. Do not retry unavailable
            # resources, authorization errors, or oversized responses.
            if attempt == 3 or isinstance(error, urllib.error.HTTPError) and error.code not in (408,429,500,502,503,504):
                raise
            delay = 2**attempt
            if isinstance(error, urllib.error.HTTPError):
                retry = error.headers.get('Retry-After','') if error.headers else ''
                if retry.isdigit():delay=max(delay,min(int(retry),30))
                error.close()
            time.sleep(delay)
    return payload, metadata


def _file_sha256(path, chunk_bytes=1024**2):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(chunk_bytes), b''):
            digest.update(chunk)
    return digest.hexdigest()


class DownloadCache:
    def __init__(self, root, budget_bytes=2 * 1024**3):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.blobs = self.root / 'blobs'
        self.blobs.mkdir(exist_ok=True)
        if budget_bytes <= 0:
            raise ValueError('Cache budget must be positive')
        self.budget = budget_bytes
        self.db = sqlite3.connect(self.root / 'index.sqlite', timeout=60)
        self.db.execute('CREATE TABLE IF NOT EXISTS artifacts (url TEXT PRIMARY KEY, sha TEXT, size INTEGER, accessed REAL, metadata TEXT, pinned INTEGER DEFAULT 0)')

    def close(self):
        self.db.close()

    def _path(self, sha):
        if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('Invalid managed blob hash')
        path = self.blobs / sha
        if path.is_symlink():
            raise ValueError('Cache blobs cannot be symbolic links')
        return path

    def get(self, url):
        row = self.db.execute('SELECT sha, size, metadata FROM artifacts WHERE url=?', (url,)).fetchone()
        if not row:
            return None
        path = self._path(row[0])
        if not path.is_file() or path.stat().st_size != row[1] or _file_sha256(path) != row[0]:
            self.db.execute('DELETE FROM artifacts WHERE url=?', (url,))
            if not self.db.execute('SELECT 1 FROM artifacts WHERE sha=?', (row[0],)).fetchone():
                path.unlink(missing_ok=True)
            self.db.commit()
            return None
        self.db.execute('UPDATE artifacts SET accessed=? WHERE url=?', (time.time(), url))
        self.db.commit()
        return path, json.loads(row[2])

    def put(self, url, payload, metadata=None):
        if len(payload) > self.budget:
            raise ValueError('Artifact exceeds the configured cache budget')
        sha = hashlib.sha256(payload).hexdigest()
        info = dict(metadata or {}, sha256=sha, bytes=len(payload), request=url)
        path = self._path(sha)
        # Serialize writers and eviction. Readers receive immutable content-addressed files.
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            previous = self.db.execute('SELECT sha FROM artifacts WHERE url=?', (url,)).fetchone()
            unique = self.db.execute('SELECT sha, MAX(size), MAX(pinned), MIN(accessed) FROM artifacts GROUP BY sha ORDER BY MIN(accessed)').fetchall()
            total = sum(r[1] for r in unique if r[0] != sha) + len(payload)
            victims = []
            for old_sha, size, pinned, accessed in unique:
                if total <= self.budget:
                    break
                if not pinned and old_sha != sha:
                    victims.append(old_sha)
                    total -= size
            if total > self.budget:
                raise ValueError('Pinned downloads leave insufficient cache space')
            for old_sha in victims:
                self._path(old_sha).unlink(missing_ok=True)
                self.db.execute('DELETE FROM artifacts WHERE sha=?', (old_sha,))
            fd, temporary = tempfile.mkstemp(prefix='download-', dir=self.blobs)
            try:
                with os.fdopen(fd, 'wb') as output:
                    output.write(payload)
                os.replace(temporary, path)
            finally:
                Path(temporary).unlink(missing_ok=True)
            self.db.execute('INSERT INTO artifacts VALUES(?,?,?,?,?,0) ON CONFLICT(url) DO UPDATE SET sha=excluded.sha,size=excluded.size,accessed=excluded.accessed,metadata=excluded.metadata', (url, sha, len(payload), time.time(), json.dumps(info)))
            if previous and previous[0] != sha and not self.db.execute('SELECT 1 FROM artifacts WHERE sha=?', previous).fetchone():
                self._path(previous[0]).unlink(missing_ok=True)
        return path, info

    def fetch(self, url, max_bytes=32 * 1024**2):
        cached = self.get(url)
        if cached:
            return cached
        payload, metadata = fetch_bytes(url, min(max_bytes, self.budget))
        return self.put(url, payload, metadata)

    def pin(self, url, value=True):
        with self.db:
            self.db.execute('UPDATE artifacts SET pinned=? WHERE url=?', (int(value), url))

    def stats(self):
        rows = self.db.execute('SELECT sha, MAX(size), MAX(pinned) FROM artifacts GROUP BY sha').fetchall()
        return {'budget_bytes': self.budget, 'managed_bytes': sum(r[1] for r in rows), 'blobs': len(rows), 'pinned_bytes': sum(r[1] for r in rows if r[2])}
