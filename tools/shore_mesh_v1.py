"""MIT. Water-surface triangulation that follows the shoreline (used by prepare_inland_water_v2 and the v3 river meshes).

Why: the water material reads the distance to the shore from a per-vertex value (shore_fade = distance / 4 m: waterline
foam, exposed-shore wind foam). On the plain tiled mesh (generate_road_surfaces.mesh: square `step` tiles, constrained
Delaunay only in the tiles the shore cuts) the first vertices inside the shore are tile corners, so the interpolated
distance - and every contour drawn from it - follows the 2 m tile staircase: a pale stepped band along every shore.

Here the band from the shore to RINGS_M[-1] is meshed between inward offset rings of the water polygon (each ring
segmentized to <= SEG_M), so the interpolated distance is exact on every ring and linear between them: contours follow
the real shoreline curve. The interior keeps the tiled mesh at `step`. Same output format as mesh().
"""
import shapely
from shapely.geometry.polygon import orient

from generate_road_surfaces import mesh, polygons

RINGS_M = (0.3, 0.7, 1.2, 1.8, 2.6, 4.0)
SEG_M = 0.8


def shore_mesh(water, step, rings=RINGS_M, seg=SEG_M):
    if water.is_empty:
        return {'vertices': [], 'triangles': []}
    offs = [shapely.segmentize(water, seg)]
    for r in rings:
        o = water.buffer(-r, quad_segs=4)
        if o.is_empty:
            break
        offs.append(shapely.segmentize(o, seg))
    core = offs[-1] if len(offs) > 1 else None
    out = mesh(core, step=step) if core is not None and core.area > 1e-6 else {'vertices': [], 'triangles': []}
    vertices, triangles = out['vertices'], out['triangles']
    index = {(v[0], v[1]): i for i, v in enumerate(vertices)}
    bands = [offs[i].difference(offs[i + 1]) for i in range(len(offs) - 1)] if len(offs) > 1 else [offs[0]]
    for band in bands:
        for poly in polygons(band):
            if poly.area < 1e-8:
                continue
            for tri in shapely.constrained_delaunay_triangles(poly).geoms:
                for px, py in list(orient(tri, sign=1).exterior.coords)[:3]:
                    key = (round(px, 6), round(py, 6))
                    if key not in index:
                        index[key] = len(vertices); vertices.append([*key, 0])
                    triangles.append(index[key])
    return {'vertices': vertices, 'triangles': triangles}
