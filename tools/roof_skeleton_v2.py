"""MIT. Weighted straight skeleton of polygons with holes (roof generator v2 / roof7; pure geometry, no scene I/O).

Kinetic wavefront simulation: every footprint edge moves inward at its weight (1 = pitched roof face, 0 = gable end:
the edge stays put and its neighbours slide along it), vertices move along the bisectors of their two edge lines.
Events, processed in time order with a tolerance:
  * edge event: an edge shrinks to zero length (its two vertices merge into one node);
  * split event: a reflex vertex reaches a non-adjacent edge (the loop splits in two, or a hole loop merges into the
    outer loop);
  * degenerate loops (< 3 vertices or ~zero area: ridges, apexes) terminate and leave their edges as top arcs.
The result is a planar graph of nodes (x, y, t) and arcs (vertex trajectories / top arcs). Each face of a moving edge is
traced from its footprint edge around the arcs that border it and triangulated (constrained Delaunay without Steiner
points): faces share arcs and nodes, so the roof is watertight (no cracks, no T-junctions). With t_stop the simulation stops
early and the remaining wavefront loops are returned (flat tops / mansard upper stages). Roof height = f(t).
Zero-weight faces report their profile (nodes on the edge line: the gable wall top).

Robustness: input rings are cleaned (duplicate / collinear / spike vertices), events are resolved with a length tolerance
relative to the footprint size, every step forces the earliest event, iterations are bounded; any inconsistency raises
SkeletonError so callers fall back explicitly.
"""
from __future__ import annotations

import math

import numpy as np

VERSION = 'roof_skeleton_v2'


class SkeletonError(ValueError):
    pass


class _V:
    __slots__ = ('p', 'fin', 'fout', 'prev', 'next', 'node', 'u', 'alive')

    def __init__(self, p, fin, fout, node):
        self.p = np.asarray(p, float); self.fin = fin; self.fout = fout; self.node = node
        self.prev = self.next = None; self.u = None; self.alive = True


def clean_ring(points, tol=0.02, min_edge=0.05):
    """Remove duplicate, collinear (deviation < tol m) and spike vertices; returns a list of (x, y) or raises."""
    pts = [tuple(map(float, p[:2])) for p in points]
    changed = True
    while changed and len(pts) >= 3:
        changed = False
        n = len(pts)
        for i in range(n):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            if math.dist(a, b) < min_edge:
                pts.pop(i); changed = True; break
            ac = math.dist(a, c)
            cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if ac < 1e-9 or abs(cr) / ac < tol:
                # collinear (or a spike folding back onto itself): drop the middle vertex
                pts.pop(i); changed = True; break
    if len(pts) < 3:
        raise SkeletonError('degenerate ring')
    return pts


def _area(pts):
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))


class Skeleton:
    """loops: list of rings (outer first, then holes), any orientation (re-oriented: outer CCW, holes CW).
    weights: list (per loop) of per-edge weights (edge i = loop[i] -> loop[i+1]); default 1."""

    def __init__(self, loops, weights=None, t_stop=None, max_iter=None):
        self.loops_in = []
        self.weights_in = []
        for k, ring in enumerate(loops):
            pts = [tuple(map(float, p[:2])) for p in ring]
            w = list(weights[k]) if weights is not None else [1.0] * len(pts)
            if len(w) != len(pts):
                raise SkeletonError('weights do not match ring')
            a = _area(pts)
            if (k == 0) != (a > 0):   # outer CCW, holes CW (interior always on the left)
                pts = pts[::-1]; w = _rev_weights(w)
            self.loops_in.append(pts); self.weights_in.append(w)
        allp = np.array([p for r in self.loops_in for p in r])
        self.anchor = allp.mean(axis=0)
        self.scale = float(np.ptp(allp, axis=0).max()) + 1.0
        self.eps = 1e-7 * self.scale + 1e-9
        self.t_stop = t_stop
        self.max_iter = max_iter or (40 * len(allp) + 200)
        self.nodes = []        # (x, y, t) absolute
        self.arcs = []         # (n0, n1, face_a, face_b)
        self.faces = []        # dict(n, c, w, d, a0, b0, loop, index)
        self.top_loops = []    # node-id loops left at t_stop (with their faces per edge)
        self._run()

    # ---------------------------------------------------------------- setup
    def _node(self, p, t):
        self.nodes.append((float(p[0]), float(p[1]), float(t))); return len(self.nodes) - 1

    def _run(self):
        verts = []
        for k, (pts, w) in enumerate(zip(self.loops_in, self.weights_in)):
            P = np.asarray(pts) - self.anchor
            n = len(P)
            fids = []
            for i in range(n):
                a, b = P[i], P[(i + 1) % n]
                d = b - a; L = float(np.hypot(*d))
                if L < 1e-9:
                    raise SkeletonError('zero-length edge')
                d = d / L; nn = np.array([-d[1], d[0]])
                self.faces.append(dict(n=nn, d=d, c=float(nn @ a), w=float(w[i]), a0=None, b0=None, loop=k, index=i))
                fids.append(len(self.faces) - 1)
            vs = []
            for i in range(n):
                nd = self._node(P[i] + self.anchor, 0.0)
                v = _V(P[i], fids[i - 1], fids[i], nd)
                vs.append(v)
            for i in range(n):
                vs[i].next = vs[(i + 1) % n]; vs[i].prev = vs[i - 1]
                self.faces[fids[i]]['a0'] = vs[i].node; self.faces[fids[i]]['b0'] = vs[(i + 1) % n].node
            verts += vs
        self.verts = verts
        T = 0.0
        for it in range(self.max_iter):
            alive = [v for v in self.verts if v.alive]
            if not alive:
                break
            self._resolve(T, None)
            alive = [v for v in self.verts if v.alive]
            if not alive:
                break
            for v in alive:
                v.u = self._velocity(v)
            tau, ev = self._next_event(alive, T)
            stop = False
            if self.t_stop is not None and T + tau >= self.t_stop - 1e-12:
                tau = max(0.0, self.t_stop - T); stop = True; ev = None
            if not math.isfinite(tau):
                stop = True; tau = 0.0; ev = None
            for v in alive:
                v.p = v.p + v.u * tau
            T += tau
            if stop:
                self._resolve(T, None)
                self._terminate_all(T)
                break
            self._resolve(T, ev)
        else:
            raise SkeletonError('iteration limit')
        self.t_max = max(n[2] for n in self.nodes)

    @staticmethod
    def _cross(a, b):
        return float(a[0] * b[1] - a[1] * b[0])

    def _velocity(self, v):
        f1, f2 = self.faces[v.fin], self.faces[v.fout]
        n1, n2 = f1['n'], f2['n']
        det = self._cross(n1, n2)
        if abs(det) < 1e-9:
            if float(n1 @ n2) > 0:
                return n1 * 0.5 * (f1['w'] + f2['w'])
            return np.zeros(2)   # antiparallel neighbours: a zero-width spike, removed by the area check
        A = np.array([n1, n2]); rhs = np.array([f1['w'], f2['w']])
        u = np.linalg.solve(A, rhs)
        sp = float(np.hypot(*u))
        if sp > 1e4:   # nearly antiparallel: clamp (resolved as a degenerate loop / collapse right away)
            u = u / sp * 1e4
        return u

    def _reflex(self, v):
        return self._cross(self.faces[v.fin]['d'], self.faces[v.fout]['d']) < -1e-9

    def _next_event(self, alive, T):
        best = math.inf; ev = None
        for v in alive:
            w = v.next
            d = self.faces[v.fout]['d']
            L = float((w.p - v.p) @ d); dL = float((w.u - v.u) @ d)
            if dL < -1e-12:
                t = max(0.0, L / -dL)
                if t < best:
                    best, ev = t, ('edge', v)
        reflex = [v for v in alive if self._reflex(v)]
        if reflex:
            starts = alive
            for v in reflex:
                for a in starts:
                    b = a.next
                    if a is v or b is v:
                        continue
                    f = self.faces[a.fout]
                    num = float(f['n'] @ v.p) - (f['c'] + f['w'] * T)
                    den = f['w'] - float(f['n'] @ v.u)
                    if den <= 1e-12 or num < -10 * self.eps:
                        continue
                    t = max(0.0, num / den)
                    if t >= best:
                        continue
                    h = v.p + v.u * t
                    pa = a.p + a.u * t; pb = b.p + b.u * t
                    L = float((pb - pa) @ f['d'])
                    s = float((h - pa) @ f['d'])
                    if -self.eps <= s <= L + self.eps and L > -self.eps:
                        best, ev = t, ('split', v, a)
        return best, ev

    # ---------------------------------------------------------------- events
    def _end(self, v, node):
        """End the trajectory arc of v at node."""
        if v.node != node:
            self.arcs.append((v.node, node, v.fin, v.fout))
        v.alive = False

    def _node_at(self, p, T, cands):
        for nd in cands:
            x, y, t = self.nodes[nd]
            if abs(t - T) < 1e-9 and math.hypot(x - self.anchor[0] - p[0], y - self.anchor[1] - p[1]) < 100 * self.eps:
                return nd
        return self._node(p + self.anchor, T)

    def _loops(self):
        seen = set(); out = []
        for v in self.verts:
            if not v.alive or id(v) in seen:
                continue
            loop = []; x = v
            while id(x) not in seen:
                seen.add(id(x)); loop.append(x); x = x.next
                if not x.alive:
                    raise SkeletonError('broken loop')
            out.append(loop)
        return out

    def _collapse(self, v, T):
        w = v.next
        mid = 0.5 * (v.p + w.p)
        N = self._node_at(mid, T, [v.node, w.node])
        x = _V(mid, v.fin, w.fout, N)
        x.prev = v.prev; x.next = w.next
        v.prev.next = x; w.next.prev = x
        self._end(v, N); self._end(w, N)
        self.verts.append(x)
        if v.prev is w:   # 2-vertex loop collapsed to one vertex
            x.prev = x.next = x

    def _split(self, v, a, T):
        b = a.next
        N = self._node_at(v.p, T, [v.node])
        v1 = _V(v.p, a.fout, v.fout, N); v2 = _V(v.p, v.fin, a.fout, N)
        nxt, prv = v.next, v.prev
        v1.prev = a; v1.next = nxt; a.next = v1; nxt.prev = v1
        v2.prev = prv; v2.next = b; prv.next = v2; b.prev = v2
        self._end(v, N)
        self.verts += [v1, v2]

    def _terminate(self, loop, T):
        nodes = {}
        cands = []
        for v in loop:
            nd = self._node_at(v.p, T, cands + [v.node])
            nodes[id(v)] = nd; cands.append(nd)
            self._end(v, nd)
        uniq = sorted(set(nodes.values()))
        for v in loop:
            a, b = nodes[id(v)], nodes[id(v.next)]
            if a == b:
                continue
            # a degenerate loop folds edges onto each other (ridges): split each top arc at the loop's other nodes on it,
            # so the faces on both sides share the same nodes (no T-junctions)
            pa = np.array(self.nodes[a][:2]); pb = np.array(self.nodes[b][:2])
            chain = [(0.0, a)]
            for nd in uniq:
                if nd in (a, b):
                    continue
                dist, s = self._seg_dist(np.array(self.nodes[nd][:2]), pa, pb)
                if dist < 100 * self.eps and 1e-9 < s < 1 - 1e-9:
                    chain.append((s, nd))
            chain.sort(); chain.append((1.0, b))
            for (s0, n0), (s1, n1) in zip(chain, chain[1:]):
                self.arcs.append((n0, n1, v.fout, None))
        ids = [nodes[id(v)] for v in loop]
        ring = [ids[0]] + [n for k, n in enumerate(ids[1:], 1) if n != ids[k - 1]]
        if len(ring) > 1 and ring[-1] == ring[0]:
            ring.pop()
        if len(ring) >= 3 and len(set(ring)) == len(ring):
            # a nearly degenerate loop (sliver) is closed by a flat polygon so the roof stays watertight
            from shapely.geometry import Polygon
            pts = [self.nodes[n][:2] for n in ring]
            poly = Polygon(pts)
            if poly.is_valid and poly.area > 1e-12:
                self.top_loops.append(dict(nodes=ring, faces=[v.fout for v in loop if nodes[id(v)] in ring], stop=False))
        return ids

    def _terminate_all(self, T):
        for loop in self._loops():
            n0 = len(self.top_loops)
            self._terminate(loop, T)
            for t in self.top_loops[n0:]:
                t['stop'] = True

    def _seg_dist(self, p, a, b):
        ab = b - a; L2 = float(ab @ ab)
        s = 0.0 if L2 < 1e-24 else min(1.0, max(0.0, float((p - a) @ ab) / L2))
        return float(np.hypot(*(a + ab * s - p))), s

    def _resolve(self, T, ev):
        tol = 100 * self.eps
        forced = ev
        for _ in range(10 * len(self.verts) + 50):
            changed = False
            for loop in self._loops():
                pts = [tuple(v.p) for v in loop]
                if len(loop) < 3 or abs(_area(pts)) < tol * max(1e-9, sum(math.dist(p, q) for p, q in zip(pts, pts[1:] + pts[:1]))) * 0.5:
                    self._terminate(loop, T); changed = True; break
                for v in loop:
                    if v.fin == v.fout:   # vertex inside one straight edge (two fragments of a face re-joined): drop it
                        v.prev.next = v.next; v.next.prev = v.prev
                        N = self._node_at(v.p, T, [v.node])
                        if N != v.node:
                            self.arcs.append((v.node, N, v.fin, None))
                        v.alive = False
                        changed = True; break
                    if float(np.hypot(*(v.next.p - v.p))) < tol and v.next is not v:
                        self._collapse(v, T); changed = True; break
                if changed:
                    break
            if changed:
                forced = None if forced and not forced[1].alive else forced
                continue
            # splits
            alive = [v for v in self.verts if v.alive]
            for v in alive:
                if not self._reflex(v):
                    continue
                for a in alive:
                    b = a.next
                    if a is v or b is v:
                        continue
                    dist, s = self._seg_dist(v.p, a.p, b.p)
                    if dist < tol:
                        f = self.faces[a.fout]
                        if float(f['n'] @ (v.p - a.p)) > -tol:
                            self._split(v, a, T); changed = True; break
                if changed:
                    break
            if changed:
                forced = None if forced and not forced[1].alive else forced
                continue
            if forced is not None and forced[1].alive:   # earliest event not caught by the tolerance: apply it
                if forced[0] == 'edge':
                    self._collapse(forced[1], T)
                elif forced[2].alive and forced[2].next is not forced[1] and forced[2] is not forced[1]:
                    self._split(forced[1], forced[2], T)
                forced = None
                continue
            return
        raise SkeletonError('event resolution did not converge')

    # ---------------------------------------------------------------- faces
    def face_polygon(self, f):
        """Node ids around the face of edge f (footprint edge a0 -> b0, then up / around the arcs back to a0)."""
        F = self.faces[f]
        adj = {}
        for k, (n0, n1, fa, fb) in enumerate(self.arcs):
            if fa == f or fb == f:
                adj.setdefault(n0, []).append((k, n1)); adj.setdefault(n1, []).append((k, n0))
        a0, b0 = F['a0'], F['b0']
        path = [a0, b0]; used = set(); cur, prev = b0, a0
        for _ in range(len(self.arcs) + 2):
            if cur == a0:
                break
            cands = [(k, o) for k, o in adj.get(cur, []) if k not in used]
            if not cands:
                raise SkeletonError(f'open face {f}')
            if len(cands) > 1:
                px, py, _ = self.nodes[cur]; qx, qy, _ = self.nodes[prev]
                back = math.atan2(qy - py, qx - px)

                def cw(c):
                    ox, oy, _ = self.nodes[c[1]]
                    ang = math.atan2(oy - py, ox - px)
                    d = (back - ang) % (2 * math.pi)
                    return d if d > 1e-9 else 2 * math.pi
                cands.sort(key=cw)
            k, o = cands[0]
            used.add(k); prev, cur = cur, o
            path.append(o)
        else:
            raise SkeletonError(f'unclosed face {f}')
        return path[:-1]

    def gable_profile(self, f):
        """Zero-weight face: (s along the edge, t) of the nodes on the edge line, a0 -> b0, upper envelope."""
        F = self.faces[f]
        ids = {n for n0, n1, fa, fb in self.arcs if f in (fa, fb) for n in (n0, n1)} | {F['a0'], F['b0']}
        a = np.array(self.nodes[F['a0']][:2]); d = F['d']; nn = F['n']
        pts = []
        for i in ids:
            x, y, t = self.nodes[i]
            q = np.array([x, y]) - a
            if abs(float(q @ nn)) < 1e-3:
                pts.append((float(q @ d), t, i))
        pts.sort()
        return pts


def _rev_weights(w):
    """Edge weights after reversing a ring: edge i (p_i -> p_i+1) becomes edge n-2-i of the reversed ring."""
    n = len(w)
    return [w[(n - 2 - i) % n] for i in range(n)]


def triangulate_polygon(coords, holes=()):
    """Constrained Delaunay triangles of a polygon (no Steiner points): list of 3-tuples of (x, y)."""
    import shapely
    from shapely.geometry import Polygon
    poly = Polygon(coords, holes)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area < 1e-9:
        return []
    tris = shapely.constrained_delaunay_triangles(poly)
    out = []
    for g in getattr(tris, 'geoms', []):
        c = list(g.exterior.coords)[:3]
        if abs(_area(c)) > 1e-10:
            out.append(tuple(tuple(p) for p in c))
    return out


def mesh(sk, zfun, top_holes=True):
    """Roof mesh of a skeleton: vertices (x, y, zfun(t)) shared per node, CCW triangles (normals up).
    Moving faces (w > 0) + flat tops of the loops left at t_stop (zfun(t_stop))."""
    from shapely.geometry import Polygon
    key = {}
    for i, (x, y, t) in enumerate(sk.nodes):
        key.setdefault((x, y), i)
    verts = {}; out_v = []; tris = []

    def vid(n):
        if n not in verts:
            x, y, t = sk.nodes[n]
            verts[n] = len(out_v); out_v.append([x, y, float(zfun(t))])
        return verts[n]

    def lookup(p):
        n = key.get((p[0], p[1]))
        if n is None:   # constrained Delaunay keeps input coordinates; tolerate float noise
            arr = np.array([nd[:2] for nd in sk.nodes]); k = int(np.argmin(np.hypot(*(arr - np.asarray(p)).T)))
            if math.dist(arr[k], p) > 1e-6:
                raise SkeletonError('triangulation vertex not on a node')
            n = k
        return n

    def add(tri_nodes):
        a, b, c = (vid(n) for n in tri_nodes)
        pa, pb, pc = out_v[a], out_v[b], out_v[c]
        if _area([pa[:2], pb[:2], pc[:2]]) < 0:
            b, c = c, b
        tris.extend((a, b, c))
    faces_done = []
    for f, F in enumerate(sk.faces):
        if F['w'] <= 0:
            continue
        ring = sk.face_polygon(f)
        coords = [sk.nodes[n][:2] for n in ring]
        # repeated nodes (face touching itself at an event point) are split by triangulation of the valid polygon
        for tri in triangulate_polygon(coords):
            add([lookup(p) for p in tri])
        faces_done.append(f)
    if sk.top_loops:
        loops = [[sk.nodes[n][:2] for n in t['nodes']] for t in sk.top_loops]
        outers = [l for l in loops if _area(l) > 0]; holes = [l for l in loops if _area(l) < 0]
        for o in outers:
            po = Polygon(o)
            hs = [h for h in holes if po.contains(Polygon(h).representative_point())] if top_holes else []
            for tri in triangulate_polygon(o, hs):
                add([lookup(p) for p in tri])
    return out_v, tris


def t_field(sk, xy):
    """Skeleton time t at points (NaN outside): planar interpolation inside the moving faces / flat tops."""
    V, T = mesh(sk, lambda t: t)
    return surface(V, T, xy)


def surface(V, T, xy):
    """Max z of the triangles covering each point (NaN where none); vectorised over points per triangle."""
    V = np.asarray(V, float); T = np.asarray(T, int).reshape(-1, 3)
    xy = np.asarray(xy, float)
    out = np.full(len(xy), np.nan)
    if not len(T) or not len(xy):
        return out
    for a, b, c in V[T]:
        x0, x1 = min(a[0], b[0], c[0]) - 1e-6, max(a[0], b[0], c[0]) + 1e-6
        y0, y1 = min(a[1], b[1], c[1]) - 1e-6, max(a[1], b[1], c[1]) + 1e-6
        m = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        if not m.any():
            continue
        p = xy[m]
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        l1 = ((b[1] - c[1]) * (p[:, 0] - c[0]) + (c[0] - b[0]) * (p[:, 1] - c[1])) / d
        l2 = ((c[1] - a[1]) * (p[:, 0] - c[0]) + (a[0] - c[0]) * (p[:, 1] - c[1])) / d
        l3 = 1 - l1 - l2
        hit = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        if hit.any():
            z = l1 * a[2] + l2 * b[2] + l3 * c[2]
            idx = np.flatnonzero(m)[hit]
            out[idx] = np.fmax(out[idx], z[hit])
    return out
