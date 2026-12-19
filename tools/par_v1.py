"""MIT. Ordered thread map for chunked numpy / shapely loops (performance only).

shapely 2 (GEOS) and numpy release the GIL inside vectorised calls, so independent chunks of a large point / polygon
array run concurrently in threads. pmap returns results in input order; callers reduce them in that order, so the
output is the same as the original serial loop. TT_THREADS overrides the worker count (1 = serial).
"""
import os
from concurrent.futures import ThreadPoolExecutor

THREADS = int(os.environ.get('TT_THREADS') or min(16, os.cpu_count() or 4))


def pmap(fn, items, threads=None):
    items = list(items)
    n = min(threads or THREADS, len(items))
    if n <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(fn, items))
