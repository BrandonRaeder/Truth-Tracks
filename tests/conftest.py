"""Shared pytest setup: tests write scratch files under <repo>/tmp (git-ignored)."""
from pathlib import Path

(Path(__file__).resolve().parents[1] / 'tmp').mkdir(exist_ok=True)
