"""Season-windowed Sentinel-2 L2A composites via tools/global_rasters.py (unchanged).

global_rasters.download_global() selects scenes from a whole acquisition year.
download_global_seasonal() reuses it as-is but (a) restricts the STAC search
results to acquisition months in `months`, and (b) namespaces the cache key
with the month window so a year-wide crop is never returned for a seasonal
request (and vice versa). The original function and its defaults are not
modified; the substitution is scoped to the call.
"""
import contextlib
import datetime as dt

import global_rasters


class _SeasonCache:
    """Cache proxy: same storage, month-window-specific product keys."""

    def __init__(self, inner, suffix):
        self.inner, self.suffix = inner, suffix

    def get(self, key):
        return self.inner.get(key + self.suffix)

    def put(self, key, payload, metadata):
        return self.inner.put(key + self.suffix, payload, metadata)

    def __getattr__(self, name):  # fetch(), etc. pass through (STAC pages are season-agnostic)
        return getattr(self.inner, name)


@contextlib.contextmanager
def _month_filter(months):
    original = global_rasters.search

    def search(collection, bbox, cache, year=None):
        items, pages = original(collection, bbox, cache, year)
        keep = [it for it in items
                if dt.datetime.fromisoformat(it['properties']['datetime'].replace('Z', '+00:00')).month in months]
        return keep, pages
    global_rasters.search = search
    try:
        yield
    finally:
        global_rasters.search = original


def month_window(center_month, half_width=1):
    return sorted({((center_month - 1 + d) % 12) + 1 for d in range(-half_width, half_width + 1)})


def download_global_seasonal(kind, bbox, size, cache, year=None, months=None):
    if not months:
        return global_rasters.download_global(kind, bbox, size, cache, year)
    months = sorted(set(int(m) for m in months))
    suffix = '#months=' + ','.join(map(str, months))
    with _month_filter(set(months)):
        path, meta = global_rasters.download_global(kind, bbox, size, _SeasonCache(cache, suffix), year)
    return path, {**meta, 'season_window': {'months': months, 'rule': 'STAC items restricted to these acquisition months; '
                                                                       'older years fill gaps as in global_rasters'}}
