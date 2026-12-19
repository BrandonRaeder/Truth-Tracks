"""MIT. Index a Geofabrik OSM extract (.osm.pbf, ODbL) for tools/osm_local_server_v1.py, which answers the build's
Overpass queries locally for places inside an indexed region.

    python tools/osm_local_index_v1.py <region.osm.pbf> <region.poly> [--out $TT_WORK_ROOT/cache/osm_local/<name>]

Stored (numpy + pickle, loaded once by the server):
  nodes.npz      tagged nodes: id, x, y (1e-7 degrees, as in the file and in Overpass)
  ways.npz       way id, offsets into the way-node arrays (ref, x, y), bbox per way
  wnodes.npz     way node refs + coordinates (every node of every way, in way order)
  tags.pkl       tags of tagged nodes / ways / relations (dict per element, same order as the arrays)
  rels.pkl       relations: id, members (type, ref, role), tags
  meta.json      source file, sha256, snapshot timestamp (osmosis_replication_timestamp), region polygon
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import osmium


def read_poly(path):
    """Geofabrik .poly -> list of rings (lon, lat) of the outer polygons (holes: '!' sections) with their sign."""
    rings, cur, name = [], None, None
    for line in Path(path).read_text(encoding='utf-8').splitlines()[1:]:
        s = line.strip()
        if not s:
            continue
        if s == 'END':
            if cur is not None:
                rings.append((name, cur)); cur = None
            continue
        if cur is None:
            name = s; cur = []
            continue
        x, y = map(float, s.split()[:2]); cur.append((x, y))
    return [{'hole': n.startswith('!'), 'points': pts} for n, pts in rings]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pbf', type=Path); ap.add_argument('poly', type=Path); ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    name = a.pbf.name.split('-latest')[0].split('.osm')[0]
    out = a.out or Path(str(WORK_ROOT / 'cache/osm_local')) / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    header = osmium.io.Reader(str(a.pbf), osmium.osm.osm_entity_bits.NOTHING).header()
    stamp = header.get('osmosis_replication_timestamp') or header.get('timestamp') or ''

    nid, nx, ny, ntags = [], [], [], []
    for o in osmium.FileProcessor(str(a.pbf), osmium.osm.NODE).with_filter(osmium.filter.EmptyTagFilter()):
        nid.append(o.id); nx.append(o.location.x); ny.append(o.location.y); ntags.append(dict(o.tags))
    print('tagged nodes', len(nid), round(time.time() - t0), 's', flush=True)

    wid, woff, wtags = [], [0], []
    refs, xs, ys = [], [], []
    rid, rmem, rtags = [], [], []
    for o in osmium.FileProcessor(str(a.pbf), osmium.osm.NODE | osmium.osm.WAY | osmium.osm.RELATION).with_locations():
        if o.is_way():
            wid.append(o.id); wtags.append(dict(o.tags))
            for n in o.nodes:
                refs.append(n.ref)
                loc = n.location
                if loc.valid():
                    xs.append(loc.x); ys.append(loc.y)
                else:
                    xs.append(2**31 - 1); ys.append(2**31 - 1)   # missing in the extract: answers needing it fall back
            woff.append(len(refs))
        elif o.is_relation():
            rid.append(o.id); rmem.append([(m.type, m.ref, m.role) for m in o.members]); rtags.append(dict(o.tags))
    print('ways', len(wid), 'way nodes', len(refs), 'relations', len(rid), round(time.time() - t0), 's', flush=True)

    refs = np.asarray(refs, np.int64); xs = np.asarray(xs, np.int32); ys = np.asarray(ys, np.int32)
    woff = np.asarray(woff, np.int64)
    ok = xs != 2**31 - 1
    # per-way bbox (valid nodes only) via reduceat
    big = np.iinfo(np.int32).max; small = np.iinfo(np.int32).min
    xv = np.where(ok, xs, big); yv = np.where(ok, ys, big)
    starts = woff[:-1]
    nonempty = woff[1:] > starts
    minx = np.full(len(wid), big, np.int32); miny = minx.copy()
    maxx = np.full(len(wid), small, np.int32); maxy = maxx.copy()
    if nonempty.any():
        idx = starts[nonempty]
        minx[nonempty] = np.minimum.reduceat(xv, idx)[:nonempty.sum()]
        miny[nonempty] = np.minimum.reduceat(yv, idx)[:nonempty.sum()]
        xa = np.where(ok, xs, small); ya = np.where(ok, ys, small)
        maxx[nonempty] = np.maximum.reduceat(xa, idx)[:nonempty.sum()]
        maxy[nonempty] = np.maximum.reduceat(ya, idx)[:nonempty.sum()]
    np.savez(out / 'nodes.npz', id=np.asarray(nid, np.int64), x=np.asarray(nx, np.int32), y=np.asarray(ny, np.int32))
    np.savez(out / 'ways.npz', id=np.asarray(wid, np.int64), off=woff, minx=minx, miny=miny, maxx=maxx, maxy=maxy)
    np.savez(out / 'wnodes.npz', ref=refs, x=xs, y=ys)
    with open(out / 'tags.pkl', 'wb') as fh:
        pickle.dump({'node': ntags, 'way': wtags}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    with open(out / 'rels.pkl', 'wb') as fh:
        pickle.dump({'id': rid, 'members': rmem, 'tags': rtags}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    h = hashlib.sha256()
    with open(a.pbf, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b''):
            h.update(chunk)
    meta = {'name': name, 'source_file': str(a.pbf), 'source_sha256': h.hexdigest(), 'source_bytes': a.pbf.stat().st_size,
            'snapshot': stamp, 'provider': 'Geofabrik extract of OpenStreetMap', 'license': 'ODbL-1.0',
            'attribution_url': 'https://www.openstreetmap.org/copyright', 'poly': read_poly(a.poly),
            'indexed_unix_s': time.time(), 'schema': 1}
    (out / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
    print(json.dumps({k: meta[k] for k in ('name', 'snapshot', 'source_bytes')}), round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
