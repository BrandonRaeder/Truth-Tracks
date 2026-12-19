"""MIT. Scan the repository for personal / machine-specific data before sharing.

    python tools/release/scan_private.py [--extra-patterns FILE] [paths...]

Flags (in every text file outside .git, Content, Binaries, Intermediate, Saved, DerivedDataCache):
  * Windows user-profile paths (C:\\Users\\<name>\\...) other than the <HOME> placeholder;
  * absolute work-drive paths that should go through TT_WORK_ROOT ($TT_WORK_ROOT/...);
  * credential-shaped strings: Google API keys, AWS access keys, GitHub / Slack / OpenAI / Anthropic tokens, private keys.
--extra-patterns FILE adds one regular expression per line (e.g. your own name, e-mail, machine name). Keep that file
outside the repository: the point is to never write those strings here. Exit code 1 when anything is found.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {'.git', 'Content', 'Binaries', 'Intermediate', 'Saved', 'DerivedDataCache', '.venv', '.venv-radar', '__pycache__',
             'Packaged', '.pytest_cache', 'node_modules'}
TEXT_EXT = {'.log', '.py', '.cpp', '.h', '.inl', '.cs', '.ini', '.ps1', '.sh', '.bat', '.cmd', '.json', '.md', '.txt', '.csv', '.html',
            '.js', '.yaml', '.yml', '.toml', '.xml', '.geojson', '.usf', '.ush', '.uplugin', '.uproject', '.cfg', ''}
PATTERNS = {
    'user-profile path': r'[A-Za-z]:(?:\\\\|\\|/)+Users(?:\\\\|\\|/)+(?!<HOME>|Public\b|Default\b|<user>|USERNAME\b|%USERNAME%)[A-Za-z0-9._ -]{2,}',
    'work-drive path': r'\b[D-Z]:(?:\\\\|\\|/)+TruthTracks\b',
    'google api key': r'AIza[0-9A-Za-z_\-]{35}',
    'aws access key': r'\bAKIA[0-9A-Z]{16}\b',
    'github token': r'\bgh[pousr]_[A-Za-z0-9]{36,}\b',
    'slack token': r'\bxox[abposr]-[A-Za-z0-9-]{10,}',
    'openai/anthropic key': r'\bsk-(?:ant-)?[A-Za-z0-9_\-]{32,}',
    'private key': r'-----BEGIN (?:RSA |EC |OPENSSH |)PRIVATE KEY-----',
}
# minified third-party web bundles kept for reports carry key-shaped constants that are not secrets
ALLOW_FILES = set()


def scan(paths, extra):
    pats = {k: re.compile(v) for k, v in PATTERNS.items()}
    for i, e in enumerate(extra):
        pats[f'extra pattern {i + 1}'] = re.compile(e, re.I)
    hits = []
    tracked = None
    if (ROOT / '.git').exists():   # in a git checkout: what would be shared = tracked + untracked-not-ignored files
        import subprocess
        out = subprocess.run(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=ROOT, capture_output=True)
        if out.returncode == 0:
            tracked = {ROOT / p for p in out.stdout.decode('utf-8', 'replace').split('\0') if p}
    for base in paths:
        files = [base] if base.is_file() else (sorted(f for f in tracked if f.is_relative_to(base)) if tracked is not None else base.rglob('*'))
        for f in files:
            if not f.is_file() or any(part in SKIP_DIRS for part in f.relative_to(ROOT).parts[:-1]):
                continue
            if f.suffix.lower() not in TEXT_EXT or f.stat().st_size > 64 * 2 ** 20:
                continue
            rel = f.relative_to(ROOT).as_posix()
            if rel in ALLOW_FILES or rel == 'tools/release/scan_private.py':
                continue
            try:
                text = f.read_text(encoding='utf-8')
            except (UnicodeDecodeError, OSError):
                continue
            for name, rx in pats.items():
                for m in rx.finditer(text):
                    line = text.count('\n', 0, m.start()) + 1
                    hits.append((rel, line, name, m.group(0)[:80]))
    return hits


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='*', type=Path)
    ap.add_argument('--extra-patterns', type=Path)
    a = ap.parse_args(argv)
    extra = [l.strip() for l in a.extra_patterns.read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('#')] if a.extra_patterns else []
    hits = scan([p.resolve() for p in a.paths] or [ROOT], extra)
    for rel, line, name, s in hits:
        print(f'{rel}:{line}: {name}: {s}')
    print(f'{len(hits)} finding(s)', file=sys.stderr)
    return 1 if hits else 0


if __name__ == '__main__':
    sys.exit(main())
