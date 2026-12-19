"""MIT. Answer the build's Overpass queries from locally indexed Geofabrik extracts (tools/osm_local_index_v1.py).

    python tools/osm_local_server_v1.py [--port 8742]       # started on demand by tools/perf_patches_v1.py

POST /interpreter  body: the Overpass QL query  ->  200 + the response bytes, or 404 when no indexed region contains the
query's bounding box / the query uses something this evaluator does not implement / an output element is incomplete in
the extract (the caller then asks the public Overpass server, as before).

Implemented subset (everything the scene tools send): [out:json|xml] settings; a union `( stmt; stmt; ... );` or one
statement; statements `node|way|relation|nwr` with filters ["k"], ["k"="v"], ["k"~"regex"] and a (s,w,n,e) bbox; the
down-recursion `(._;>;);`; `out geom;` (json) and `out body;` (xml). Semantics follow Overpass: a node is in the bbox
when inside it (edges included); a way when one of its segments meets the bbox; a relation when one of its node members
is inside or one of its way members meets the bbox. Output order: nodes, ways, relations, each by ascending id.
Coordinates are OSM's 1e-7 degree integers, printed with 7 decimals like Overpass.
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import json
import os
import pickle
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

INDEX_ROOT = Path(str(WORK_ROOT / 'cache/osm_local'))
CELL = 1000000   # 0.1 degree grid (1e-7 units) for the spatial index
MISSING = 2**31 - 1
IDLE_S = 4 * 3600


class Unsupported(Exception):
    pass


class _Ids:
    """id -> array index, as {int(i): k for k, i in enumerate(ids)} answers .get (the last index of a repeated id), from
    the sorted ids instead of a dict: tens of millions of Python ints were most of a loaded region's memory."""
    def __init__(self, ids):
        ids = np.asarray(ids, np.int64)
        if len(ids) < 2 or bool((ids[1:] >= ids[:-1]).all()):
            self.s, self.o = ids, None
        else:
            self.o = np.argsort(ids, kind='stable'); self.s = ids[self.o]

    def get(self, key, default=None):
        i = int(np.searchsorted(self.s, key, side='right')) - 1
        if i >= 0 and self.s[i] == key:
            return int(self.o[i]) if self.o is not None else i
        return default


class Region:
    """One indexed extract. Only meta.json (name, snapshot, polygon: what covers() needs) is read up front; the arrays
    and id maps (several GB of Python objects for a US state) load on first use, and at most TT_OSM_REGIONS (default 2)
    regions stay loaded - the least recently loaded one is dropped and reloads if a query needs it again. Before this
    every region ever indexed stayed in memory (37 GB after five)."""
    def __init__(self, folder):
        self.folder = folder
        self.meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
        self.rings = [(np.asarray(p['points']), p['hole']) for p in self.meta['poly']]
        self._heavy = None

    def __getattr__(self, name):  # only for attributes not set: the loaded index
        if name.startswith('__') or name in ('_heavy', 'folder', 'meta', 'rings'):
            raise AttributeError(name)
        with _load_lock:
            if self._heavy is None:
                self._load()
                _loaded.append(self)
                while len(_loaded) > int(os.environ.get('TT_OSM_REGIONS', '2')):
                    _loaded.pop(0)._unload()
        return self.__dict__[name] if name in self.__dict__ else object.__getattribute__(self, name)

    def _unload(self):
        for k in self._heavy or ():
            self.__dict__.pop(k, None)
        self._heavy = None
        import gc
        gc.collect()

    def _load(self):
        self._heavy = ()  # loading: attribute misses inside the load do not start another one
        before = set(self.__dict__)
        folder = self.folder
        n = np.load(folder / 'nodes.npz'); w = np.load(folder / 'ways.npz'); wn = np.load(folder / 'wnodes.npz')
        self.nid, self.nx, self.ny = n['id'], n['x'], n['y']
        self.wid, self.woff = w['id'], w['off']
        self.wminx, self.wminy, self.wmaxx, self.wmaxy = w['minx'], w['miny'], w['maxx'], w['maxy']
        self.ref, self.rx, self.ry = wn['ref'], wn['x'], wn['y']
        with open(folder / 'tags.pkl', 'rb') as fh:
            t = pickle.load(fh)
        self.ntags, self.wtags = t['node'], t['way']
        with open(folder / 'rels.pkl', 'rb') as fh:
            r = pickle.load(fh)
        self.rid, self.rmem, self.rtags = r['id'], r['members'], r['tags']
        self.nidx, self.widx, self.ridx = _Ids(self.nid), _Ids(self.wid), _Ids(self.rid)
        # every way node's coordinate (untagged nodes exist only there)
        order = np.argsort(self.ref, kind='stable'); self._sref = self.ref[order]; self._sord = order
        # grids
        self.ngrid = self._grid(self.nx, self.ny, self.nx, self.ny)
        valid = self.wminx <= self.wmaxx
        self.wgrid = self._grid(self.wminx, self.wminy, self.wmaxx, self.wmaxy, valid)
        # relation membership (way / node -> relations) for the bbox test
        self.rel_of_way, self.rel_of_node = {}, {}
        for k, mem in enumerate(self.rmem):
            for typ, ref, _ in mem:
                if typ == 'w':
                    self.rel_of_way.setdefault(ref, []).append(k)
                elif typ == 'n':
                    self.rel_of_node.setdefault(ref, []).append(k)
        # relations with node members: grid of those members' coordinates (untagged nodes are not in the node grid)
        rx, ry, rk = [], [], []
        for nref, ks in self.rel_of_node.items():
            xy = self.node_xy(nref)
            if xy:
                for k in ks:
                    rx.append(xy[0]); ry.append(xy[1]); rk.append(k)
        rx = np.asarray(rx, np.int64); ry = np.asarray(ry, np.int64); rk = np.asarray(rk, np.int64)
        self.rngrid = {c: rk[idx] for c, idx in self._grid(rx, ry, rx, ry).items()} if len(rk) else {}
        self._heavy = [k for k in self.__dict__ if k not in before]

    @staticmethod
    def _grid(minx, miny, maxx, maxy, valid=None):
        g = {}
        cx0 = np.floor_divide(minx.astype(np.int64), CELL); cy0 = np.floor_divide(miny.astype(np.int64), CELL)
        cx1 = np.floor_divide(maxx.astype(np.int64), CELL); cy1 = np.floor_divide(maxy.astype(np.int64), CELL)
        for i in (np.flatnonzero(valid) if valid is not None else range(len(minx))):
            for gx in range(int(cx0[i]), int(cx1[i]) + 1):
                for gy in range(int(cy0[i]), int(cy1[i]) + 1):
                    g.setdefault((gx, gy), []).append(int(i))
        return {k: np.asarray(v, np.int64) for k, v in g.items()}

    def covers(self, bbox):
        """bbox (s, w, n, e) entirely inside the region polygon (its corners and edge samples)."""
        s, w, n, e = bbox
        pts = [(w + (e - w) * t, s) for t in np.linspace(0, 1, 9)] + [(w + (e - w) * t, n) for t in np.linspace(0, 1, 9)] + \
              [(w, s + (n - s) * t) for t in np.linspace(0, 1, 9)] + [(e, s + (n - s) * t) for t in np.linspace(0, 1, 9)]
        for x, y in pts:
            outer = any(_in_ring(x, y, ring) for ring, hole in self.rings if not hole)
            if not outer or any(_in_ring(x, y, ring) for ring, hole in self.rings if hole):
                return False
        return True

    # ---- elements outside the extract (members of border-crossing relations): fetched once from the OSM API by id
    def _extra(self):
        if not hasattr(self, '_ex'):
            p = self.folder / 'extra.pkl'
            self._ex = pickle.loads(p.read_bytes()) if p.exists() else {'w': {}, 'n': {}}
            self._exlock = threading.Lock()
        return self._ex

    def _fetch_way(self, wid):
        import urllib.request
        import xml.etree.ElementTree as ET
        ex = self._extra()
        with self._exlock:
            if wid in ex['w']:
                return
            req = urllib.request.Request('https://api.openstreetmap.org/api/0.6/way/%d/full' % wid,
                                         headers={'User-Agent': 'TruthTracks/0.1 local Overpass evaluator (missing relation member)'})
            with urllib.request.urlopen(req, timeout=60) as r:
                root = ET.fromstring(r.read())
            for el in root.findall('node'):
                ex['n'][int(el.get('id'))] = (round(float(el.get('lon')) * 1e7), round(float(el.get('lat')) * 1e7),
                                              {t.get('k'): t.get('v') for t in el.findall('tag')})
            w = root.find('way')
            refs = [int(n.get('ref')) for n in w.findall('nd')]
            ex['w'][wid] = (refs, {t.get('k'): t.get('v') for t in w.findall('tag')})
            tmp = self.folder / 'extra.pkl.tmp'; tmp.write_bytes(pickle.dumps(ex)); tmp.replace(self.folder / 'extra.pkl')

    def way_key(self, wid):
        k = self.widx.get(wid)
        if k is not None:
            return k
        if wid not in self._extra()['w']:
            try:
                self._fetch_way(wid)
            except Exception as error:
                raise Unsupported('member way %d unavailable: %s' % (wid, error))
        return ('x', wid)

    def way_parts(self, key):
        """(id, refs, xs, ys, tags) of an indexed way (array index) or a fetched one (('x', id))."""
        if isinstance(key, tuple):
            refs, tags = self._extra()['w'][key[1]]
            pts = [self.node_xy(r) for r in refs]
            if any(p is None for p in pts):
                raise Unsupported('way %d incomplete' % key[1])
            return key[1], refs, [p[0] for p in pts], [p[1] for p in pts], tags
        a, b = self.woff[key], self.woff[key + 1]
        xs, ys = self.rx[a:b], self.ry[a:b]
        if (xs == MISSING).any():
            raise Unsupported('way %d incomplete in extract' % self.wid[key])
        return int(self.wid[key]), self.ref[a:b], xs, ys, self.wtags[key]

    def node_tags(self, ref):
        k = self.nidx.get(ref)
        if k is not None:
            return self.ntags[k]
        hit = self._extra()['n'].get(ref) if hasattr(self, '_ex') else None
        return hit[2] if hit else {}

    def node_xy(self, ref):
        k = self.nidx.get(ref)
        if k is not None:
            return int(self.nx[k]), int(self.ny[k])
        i = np.searchsorted(self._sref, ref)
        if i < len(self._sref) and self._sref[i] == ref:
            j = self._sord[i]
            return int(self.rx[j]), int(self.ry[j])
        hit = self._extra()['n'].get(ref)
        return (hit[0], hit[1]) if hit else None

    def cells(self, bb):
        s, w, n, e = bb
        for gx in range(int(w // CELL), int(e // CELL) + 1):
            for gy in range(int(s // CELL), int(n // CELL) + 1):
                yield gx, gy

    def nodes_in(self, bb):
        s, w, n, e = bb; out = set()
        for c in self.cells(bb):
            idx = self.ngrid.get(c)
            if idx is None:
                continue
            x, y = self.nx[idx], self.ny[idx]
            out.update(idx[(x >= w) & (x <= e) & (y >= s) & (y <= n)].tolist())
        return out

    def way_meets(self, k, bb):
        s, w, n, e = bb
        a, b = self.woff[k], self.woff[k + 1]
        x = self.rx[a:b].astype(np.int64); y = self.ry[a:b].astype(np.int64)
        if (x == MISSING).any():
            raise Unsupported('way %d incomplete in extract' % self.wid[k])
        if ((x >= w) & (x <= e) & (y >= s) & (y <= n)).any():
            return True
        for i in range(len(x) - 1):  # a segment crossing the box without a vertex inside
            if _segment_meets_box(x[i], y[i], x[i + 1], y[i + 1], w, s, e, n):
                return True
        return False

    def ways_in(self, bb):
        s, w, n, e = bb; cand = set()
        for c in self.cells(bb):
            idx = self.wgrid.get(c)
            if idx is None:
                continue
            m = (self.wminx[idx] <= e) & (self.wmaxx[idx] >= w) & (self.wminy[idx] <= n) & (self.wmaxy[idx] >= s)
            cand.update(idx[m].tolist())
        return {k for k in cand if self.way_meets(k, bb)}

    def rels_in(self, bb, nodes_bb=None, ways_bb=None):
        nodes_bb = self.nodes_in(bb) if nodes_bb is None else nodes_bb
        ways_bb = self.ways_in(bb) if ways_bb is None else ways_bb
        out = set()
        for k in ways_bb:
            out.update(self.rel_of_way.get(int(self.wid[k]), ()))
        for k in nodes_bb:
            out.update(self.rel_of_node.get(int(self.nid[k]), ()))
        return out


def _in_ring(x, y, ring):
    xs, ys = ring[:, 0], ring[:, 1]
    j = np.roll(np.arange(len(ring)), 1)
    c = ((ys > y) != (ys[j] > y)) & (x < (xs[j] - xs) * (y - ys) / np.where(ys[j] - ys == 0, 1e-300, ys[j] - ys) + xs)
    return bool(c.sum() % 2)


def _segment_meets_box(x0, y0, x1, y1, w, s, e, n):
    """Liang-Barsky clip in exact integer-ish arithmetic (float64 of 1e-7 integers is exact)."""
    dx, dy = float(x1 - x0), float(y1 - y0); t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - w), (dx, e - x0), (-dy, y0 - s), (dy, n - y0)):
        if p == 0:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                return False
    return True


# ------------------------------------------------------------------------------------------------------------ QL
STMT = re.compile(r'^(node|way|relation|nwr)((?:\["[^"]+"(?:(?:=|~)"[^"]*")?\])*)\((-?[\d.]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+)\)$')
FILT = re.compile(r'\["([^"]+)"(?:(=|~)"([^"]*)")?\]')


def parse(q):
    q = q.strip()
    m = re.match(r'^((?:\[[a-z]+:[^\]]*\])*)(.*)$', q, re.S)
    settings = dict(re.findall(r'\[([a-z]+):([^\]]*)\]', m.group(1)))
    body = m.group(2).strip().lstrip(';').strip()
    fmt = settings.get('out', 'xml')
    if fmt not in ('json', 'xml') or set(settings) - {'out', 'timeout', 'maxsize'}:
        raise Unsupported('settings ' + m.group(1))
    parts = [p.strip() for p in re.split(r';', body) if p.strip()]
    # forms: '(' a ; b ; ... ')' ['(._' '>' ')'] 'out X'   or   stmt 'out X'
    out = parts[-1]
    if out not in ('out geom', 'out body', 'out'):
        raise Unsupported(out)
    stmts, recurse = [], False
    rest = body[:body.rfind(out)].strip()
    if out == 'out':  # Overpass QL: 'out;' is 'out body;' (default verbosity)
        out = 'out body'
    if rest.endswith('(._;>;);'):
        recurse = True; rest = rest[:-len('(._;>;);')].strip()
    if rest.startswith('(') and rest.endswith(');'):
        inner = rest[1:-2]
    else:
        inner = rest
    for s in [x.strip() for x in inner.split(';') if x.strip()]:
        sm = STMT.match(s)
        if not sm:
            raise Unsupported('statement ' + s)
        filters = [(k, op, v) for k, op, v in FILT.findall(sm.group(2))]
        bb = tuple(float(v) for v in sm.group(3, 4, 5, 6))
        stmts.append((sm.group(1), filters, bb))
    if not stmts:
        raise Unsupported('empty')
    return fmt, stmts, recurse, out


def _tag_ok(tags, filters):
    for k, op, v in filters:
        if k not in tags:
            return False
        if op == '=' and tags[k] != v:
            return False
        if op == '~' and not re.search(v, tags[k]):
            return False
    return True


def evaluate(region, q):
    fmt, stmts, recurse, out = parse(q)
    N, W, R = set(), set(), set()
    for kind, filters, (s, w, n, e) in stmts:
        if not region.covers((s, w, n, e)):
            raise LookupError('outside region')
        bb = (round(s * 1e7), round(w * 1e7), round(n * 1e7), round(e * 1e7))
        if kind in ('node', 'nwr'):
            N |= {k for k in region.nodes_in(bb) if _tag_ok(region.ntags[k], filters)} if filters else _all_nodes_in(region, bb)
        if kind in ('way', 'nwr'):
            W |= {k for k in region.ways_in(bb) if _tag_ok(region.wtags[k], filters)}
        if kind in ('relation', 'nwr'):
            if not filters:
                raise Unsupported('untagged relation query')
            R |= {k for k in _relations_in(region, bb, filters)}
    node_ids = {int(region.nid[k]) for k in N}
    way_keys = set(W)
    if recurse:
        for k in R:
            for typ, ref, _ in region.rmem[k]:
                if typ == 'n':
                    node_ids.add(ref)
                elif typ == 'w':
                    way_keys.add(region.way_key(ref))
        for k in way_keys:
            node_ids.update(int(r) for r in region.way_parts(k)[1])
    if fmt == 'json':
        return _json(region, node_ids, way_keys, R, geom=out == 'out geom')
    return _xml(region, node_ids, way_keys, R)


def _all_nodes_in(region, bb):
    raise Unsupported('untagged node query')


def _relations_in(region, bb, filters):
    s, w, n, e = bb; out = set()
    cand = set()
    for c in region.cells(bb):
        for k in region.wgrid.get(c, ()):
            cand.update(region.rel_of_way.get(int(region.wid[k]), ()))
        cand.update(region.rngrid.get(c, np.zeros(0, np.int64)).tolist())
    for k in cand:
        if not _tag_ok(region.rtags[k], filters):
            continue
        for typ, ref, _ in region.rmem[k]:
            if typ == 'n':
                xy = region.node_xy(ref)
                if xy and w <= xy[0] <= e and s <= xy[1] <= n:
                    out.add(k); break
            elif typ == 'w':
                kk = region.widx.get(ref)
                if kk is not None and region.wminx[kk] <= e and region.wmaxx[kk] >= w and region.wminy[kk] <= n and \
                        region.wmaxy[kk] >= s and region.way_meets(kk, bb):
                    out.add(k); break
                # a member way outside the extract lies outside the region polygon, hence outside a covered bbox
    return out


def _c(v):
    return '%.7f' % (v / 1e7)


def _header_json(region):
    return ('{\n  "version": 0.6,\n  "generator": "Overpass API (TruthTracks local evaluator of a Geofabrik extract)",\n'
            '  "osm3s": {\n    "timestamp_osm_base": "%s",\n    "copyright": "The data included in this document is from '
            'www.openstreetmap.org. The data is made available under ODbL."\n  },\n  "elements": [\n' % region.meta['snapshot'])


def _tags_json(tags):
    return json.dumps(dict(sorted(tags.items())), ensure_ascii=False)  # Overpass prints tags by key


def _geometry(xs, ys):
    return ','.join('{"lat":%s,"lon":%s}' % (_c(y), _c(x)) for x, y in zip(xs, ys))


def _json(region, node_ids, way_keys, rels, geom):
    parts = []
    for ref in sorted(node_ids):
        xy = region.node_xy(ref)
        if xy is None:
            raise Unsupported('node %d missing' % ref)
        tags = region.node_tags(ref)
        el = '{"type":"node","id":%d,"lat":%s,"lon":%s' % (ref, _c(xy[1]), _c(xy[0]))
        if tags:
            el += ',"tags":' + _tags_json(tags)
        parts.append(el + '}')
    for wid, refs, xs, ys, tags in sorted((region.way_parts(k) for k in way_keys), key=lambda p: p[0]):
        el = '{"type":"way","id":%d' % wid
        if geom and len(xs):
            el += ',"bounds":{"minlat":%s,"minlon":%s,"maxlat":%s,"maxlon":%s}' % (_c(min(ys)), _c(min(xs)), _c(max(ys)), _c(max(xs)))
        el += ',"nodes":[' + ','.join(str(int(r)) for r in refs) + ']'
        if geom:
            el += ',"geometry":[' + _geometry(xs, ys) + ']'
        if tags:
            el += ',"tags":' + _tags_json(tags)
        parts.append(el + '}')
    for k in sorted(rels, key=lambda k: region.rid[k]):
        el = '{"type":"relation","id":%d' % region.rid[k]
        ms, allx, ally = [], [], []
        for typ, ref, role in region.rmem[k]:
            t = {'n': 'node', 'w': 'way', 'r': 'relation'}[typ]
            m = '{"type":"%s","ref":%d,"role":%s' % (t, ref, json.dumps(role, ensure_ascii=False))
            if geom and typ == 'n':
                xy = region.node_xy(ref)
                if xy is None:
                    raise Unsupported('member node missing')
                m += ',"lat":%s,"lon":%s' % (_c(xy[1]), _c(xy[0])); allx.append(xy[0]); ally.append(xy[1])
            elif geom and typ == 'w':
                _, _, xs, ys, _ = region.way_parts(region.way_key(ref))
                m += ',"geometry":[' + _geometry(xs, ys) + ']'
                allx.extend(int(v) for v in xs); ally.extend(int(v) for v in ys)
            elif geom and typ == 'r':
                raise Unsupported('relation member of relation with geometry')
            ms.append(m + '}')
        if geom and allx:
            el += ',"bounds":{"minlat":%s,"minlon":%s,"maxlat":%s,"maxlon":%s}' % (_c(min(ally)), _c(min(allx)), _c(max(ally)), _c(max(allx)))
        el += ',"members":[' + ','.join(ms) + ']'
        if region.rtags[k]:
            el += ',"tags":' + _tags_json(region.rtags[k])
        parts.append(el + '}')
    return (_header_json(region) + ',\n'.join(parts) + '\n  ]\n}\n').encode('utf-8')


def _x(s):
    return s.replace('&', '&amp;').replace('"', '&quot;').replace('<', '&lt;').replace('>', '&gt;').replace("'", '&apos;') \
        .replace('\n', '&#10;').replace('\r', '&#13;').replace('\t', '&#9;')


def _tags_xml(tags):
    return ''.join('    <tag k="%s" v="%s"/>\n' % (_x(a), _x(b)) for a, b in sorted(tags.items()))


def _xml(region, node_ids, way_keys, rels):
    out = ['<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6" generator="Overpass API (TruthTracks local evaluator of a '
           'Geofabrik extract)">\n<note>The data included in this document is from www.openstreetmap.org. The data is made available '
           'under ODbL.</note>\n<meta osm_base="%s"/>\n\n' % _x(region.meta['snapshot'])]
    for ref in sorted(node_ids):
        xy = region.node_xy(ref)
        if xy is None:
            raise Unsupported('node missing')
        tags = region.node_tags(ref)
        if tags:
            out.append('  <node id="%d" lat="%s" lon="%s">\n' % (ref, _c(xy[1]), _c(xy[0])) + _tags_xml(tags) + '  </node>\n')
        else:
            out.append('  <node id="%d" lat="%s" lon="%s"/>\n' % (ref, _c(xy[1]), _c(xy[0])))
    for wid, refs, _, _, tags in sorted((region.way_parts(k) for k in way_keys), key=lambda p: p[0]):
        out.append('  <way id="%d">\n' % wid + ''.join('    <nd ref="%d"/>\n' % r for r in refs) + _tags_xml(tags) + '  </way>\n')
    for k in sorted(rels, key=lambda k: region.rid[k]):
        out.append('  <relation id="%d">\n' % region.rid[k] +
                   ''.join('    <member type="%s" ref="%d" role="%s"/>\n' % ({'n': 'node', 'w': 'way', 'r': 'relation'}[t], r, _x(role))
                           for t, r, role in region.rmem[k]) + _tags_xml(region.rtags[k]) + '  </relation>\n')
    out.append('\n</osm>\n')
    return ''.join(out).encode('utf-8')


# ------------------------------------------------------------------------------------------------------------ server
REGIONS, LAST = [], [time.time()]
_loaded, _load_lock = [], threading.RLock()


def load_regions():
    for folder in sorted(INDEX_ROOT.glob('*/meta.json')):
        try:
            REGIONS.append(Region(folder.parent))
            print('loaded', folder.parent.name, flush=True)
        except Exception as error:
            print('skip', folder.parent, error, flush=True)


def answer(q):
    for region in list(REGIONS):
        try:
            return evaluate(region, q), region
        except LookupError:
            continue
    try:  # not covered: index this place's Geofabrik region in the background for the next builds here
        _, stmts, _, _ = parse(q)
        s, w, n, e = stmts[0][2]
        threading.Thread(target=fetch_region, args=((s + n) / 2, (w + e) / 2), daemon=True).start()
    except Exception:
        pass
    return None, None


GEOFABRIK_INDEX = 'https://download.geofabrik.de/index-v1.json'
MAX_EXTRACT_BYTES = 1536 * 1024**2
EXTRACTS = Path(str(WORK_ROOT / 'cache/osm_extracts'))
_fetching, _fetch_lock = set(), threading.Lock()


def fetch_region(lat, lon):
    """Smallest Geofabrik extract containing (lat, lon): download (pbf + poly), index, load. Once per region."""
    import subprocess
    import sys
    import urllib.request
    import shapely
    from shapely.geometry import shape, Point
    EXTRACTS.mkdir(parents=True, exist_ok=True)
    idx_file = INDEX_ROOT / 'geofabrik_index.json'
    try:
        if not idx_file.exists() or time.time() - idx_file.stat().st_mtime > 7 * 86400:
            req = urllib.request.Request(GEOFABRIK_INDEX, headers={'User-Agent': 'TruthTracks/0.1 local OSM regions'})
            with urllib.request.urlopen(req, timeout=120) as r:
                idx_file.write_bytes(r.read())
        feats = json.loads(idx_file.read_text(encoding='utf-8'))['features']
        p = Point(lon, lat)
        hits = [(shape(f['geometry']).area, f) for f in feats if f.get('geometry') and f['properties'].get('urls', {}).get('pbf')
                and shape(f['geometry']).contains(p)]
        if not hits:
            return
        _, f = min(hits, key=lambda h: h[0])
        rid = f['properties']['id'].replace('/', '_')
        with _fetch_lock:
            if rid in _fetching or (INDEX_ROOT / rid / 'meta.json').exists():
                return
            _fetching.add(rid)
        pbf_url = f['properties']['urls']['pbf']; poly_url = pbf_url.replace('-latest.osm.pbf', '.poly')
        head = urllib.request.urlopen(urllib.request.Request(pbf_url, method='HEAD', headers={'User-Agent': 'TruthTracks/0.1'}), timeout=60)
        size = int(head.headers.get('Content-Length', 0)); head.close()
        if not size or size > MAX_EXTRACT_BYTES:
            print('region', rid, 'too large for a local extract:', size, flush=True); return
        pbf, poly = EXTRACTS / (rid + '-latest.osm.pbf'), EXTRACTS / (rid + '.poly')
        for url, path in ((pbf_url, pbf), (poly_url, poly)):
            tmp = path.with_suffix(path.suffix + '.part')
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'TruthTracks/0.1'}), timeout=600) as r, open(tmp, 'wb') as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            tmp.replace(path)
        print('indexing region', rid, flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'osm_local_index_v1.py'), str(pbf), str(poly),
                        '--out', str(INDEX_ROOT / rid)], check=True)
        REGIONS.append(Region(INDEX_ROOT / rid))
        print('loaded new region', rid, flush=True)
    except Exception as error:
        print('region fetch failed', lat, lon, error, flush=True)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        LAST[0] = time.time()
        body = json.dumps({'regions': [r.meta['name'] for r in REGIONS], 'snapshots': {r.meta['name']: r.meta['snapshot'] for r in REGIONS}}).encode()
        self.send_response(200); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        LAST[0] = time.time()
        q = self.rfile.read(int(self.headers.get('Content-Length', 0))).decode('utf-8')
        try:
            payload, region = answer(q)
        except Unsupported as error:
            payload, region = None, None
            print('unsupported:', str(error)[:200], flush=True)
        if payload is None:
            self.send_response(404); self.send_header('Content-Length', '0'); self.end_headers(); return
        self.send_response(200)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('X-TT-Local-Region', region.meta['name']); self.send_header('X-TT-Snapshot', region.meta['snapshot'])
        self.end_headers(); self.wfile.write(payload)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8742); a = ap.parse_args()
    load_regions()
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    while time.time() - LAST[0] < IDLE_S:
        time.sleep(30)
    srv.shutdown()


if __name__ == '__main__':
    main()
