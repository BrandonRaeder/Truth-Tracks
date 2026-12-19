"""MIT. Key-scoped scene writes for tools that run while other tools edit the same scene file.

update_scene_keys(path, values, expect=None): re-reads the CURRENT scene file, checks that the keys the caller's result
was derived from are unchanged (expect = {key: value-as-read}; a mismatch raises, so a stale result is never written over
newer inputs), sets only the caller's keys and replaces the file atomically (temp file + os.replace: never rewritten in
place, scene files may be hard-linked into run snapshots).
"""
import json
import os
from pathlib import Path


class StaleInputs(RuntimeError):
    pass


def update_scene_keys(path, values, expect=None, remove=()):
    path = Path(path)
    current = json.loads(path.read_text(encoding='utf-8'))
    for k, v in (expect or {}).items():
        if current.get(k) != v:
            raise StaleInputs(f'{path.name}: input key {k!r} changed since it was read; re-run the generator')
    for k, v in values.items():
        current[k] = v
    for k in remove:
        current.pop(k, None)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(current, separators=(',', ':')), encoding='utf-8')
    os.replace(tmp, path)
    return path


def key_hashes(scene, keys=None):
    """sha256 of the canonical JSON of each top-level key (cheap 'was it changed' fingerprint for large scenes)."""
    import hashlib
    return {k: hashlib.sha256(json.dumps(scene.get(k), sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            for k in (scene.keys() if keys is None else keys)}


def write_changed_keys(path, scene, before, inputs=()):
    """Write the top-level keys of `scene` whose fingerprint differs from `before` (key_hashes at read time) into the
    current file; those keys and the `inputs` keys must still be as they were read (else StaleInputs)."""
    after = key_hashes(scene)
    changed = [k for k in after if after[k] != before.get(k)]
    removed = [k for k in before if k not in scene]
    path = Path(path)
    current = json.loads(path.read_text(encoding='utf-8'))
    now = key_hashes(current, set(changed) | set(removed) | set(inputs))
    for k in set(changed) | set(removed) | set(inputs):
        if now.get(k) != before.get(k) and not (k not in before and k not in current):
            raise StaleInputs(f'{path.name}: key {k!r} changed on disk since it was read; re-run the generator')
    for k in changed:
        current[k] = scene[k]
    for k in removed:
        current.pop(k, None)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(current, separators=(',', ':')), encoding='utf-8')
    os.replace(tmp, path)
    return changed
