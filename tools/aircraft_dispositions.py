"""Explicit source dispositions shared by preparation, catalogs and work queues.

A reviewed exclusion is accounted for, but is never reported as integrated.
Unlisted sources still require the normal rights/geometry/runtime checks.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / 'data/assets/aircraft_dispositions.json'


def load(path=FILE):
    # The legacy Blender bridge embeds Python3.5, whose json.loads needs text.
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version') != 1 or not isinstance(data.get('sources'), list):
        raise ValueError('Invalid aircraft dispositions')
    result = {}
    for row in data['sources']:
        sha = row.get('source_sha256', '')
        if not re.fullmatch(r'[a-f0-9]{64}', sha) or sha in result:
            raise ValueError('Invalid or duplicate disposition source')
        if row.get('decision') != 'excluded' or len(row.get('reason', '').strip()) < 30:
            raise ValueError('An exclusion requires an explicit reviewed reason')
        if not row.get('evidence') or not row.get('reconsideration'):
            raise ValueError('Exclusion evidence and reconsideration criteria required')
        result[sha] = row
    return result


def require_not_excluded(recipe, dispositions=None):
    dispositions = load() if dispositions is None else dispositions
    # Also inspect the current source, so renaming a recipe cannot bypass an
    # exclusion on an original .blend. Derived sources retain original_source.
    for key in ('original_source', 'source'):
        sha = recipe.get(key, {}).get('sha256')
        if sha in dispositions:
            raise ValueError('Aircraft source excluded: ' + dispositions[sha]['reason'])


def apply_to_queue(rows, dispositions=None, require_all_dispositions=True):
    dispositions = load() if dispositions is None else dispositions
    encountered = set()
    for row in rows:
        sha = row['source']['sha256']
        if sha not in dispositions:
            continue
        encountered.add(sha)
        if row.get('runtime_id') or row.get('runtime_ids') or row['status'] in ('runtime_verified','partially_runtime_verified'):
            raise ValueError('Excluded aircraft found in runtime registry')
        row.update(status='excluded', disposition=dispositions[sha], hold_reason=None)
    if require_all_dispositions and set(dispositions) != encountered:
        raise ValueError('Disposition does not match the downloaded source inventory')
    verified = sum(r['status'] == 'runtime_verified' for r in rows)
    excluded = sum(r['status'] == 'excluded' for r in rows)
    return dict(runtime_verified=verified, excluded=excluded,
                unresolved=len(rows)-verified-excluded, accounted_for=verified+excluded)
