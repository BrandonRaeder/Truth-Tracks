"""Release hygiene: no personal paths, machine paths or credential-shaped strings in the repository's text files.

Owner-specific strings (name, e-mail, machine name) are deliberately NOT listed here; check them locally with
    python tools/release/scan_private.py --extra-patterns <file outside the repo>
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _scanner():
    spec = importlib.util.spec_from_file_location('scan_private', ROOT / 'tools/release/scan_private.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_no_private_paths_or_credentials():
    hits = _scanner().scan([ROOT], [])
    assert not hits, '\n'.join(f'{r}:{l}: {n}: {s}' for r, l, n, s in hits[:50])


def test_tt_paths_has_no_machine_defaults():
    text = (ROOT / 'tools/tt_paths.py').read_text(encoding='utf-8')
    assert 'TT_WORK_ROOT' in text and 'D:/' not in text and 'D:\\' not in text
