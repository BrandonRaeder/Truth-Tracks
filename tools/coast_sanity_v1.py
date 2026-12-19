"""Coast sanity check and land/water repair (generic, no per-site rules).

The OSM coastline partition (enrich_geography.classify_coast) can put a whole terminal or town into the sea:
truncated extracts, closed islands and open coastline ways next to each other, or a nearest-segment side test
that picks the wrong way for a large cell. Mapped land features are independent evidence: buildings and
(non-bridge) roads are on land. When too many of them sit inside the derived water, the mask is repaired:

1. Re-partition with the length-weighted side vote of every coastline segment (prepare_water_v2.classify_marine).
2. Refine with the DEM: keep cells of the (voted) coastline water that are near sea level and not under a mapped
   building / road. Outside the coastline water only hydro-flattened surfaces near the sea reference (flat to a few cm,
   at most 1.5 m above the sea level measured in the coastline water; DEMs merged from several projects can carry
   more than one flattened level) are added, e.g. harbour basins that OSM maps inside
   an island / landuse ring. Clean the raster, keep the parts that touch a coastline or the coastline water, and fill
   small enclosed holes (moored ships, pontoons) that are still low. The DEM result is used when it passes the audit,
   else the vote result.

The DEM never runs unless the coastline partition contradicts mapped land; mapped buildings / roads always stay land,
and outside the coastline water a sloped or above-sea surface (a polder, a coastal plain) is never flooded. Bridges, bridge towers, piers and floating structures are excluded from
the evidence. Without coastline geometry nothing happens (inland water is handled elsewhere).
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

# Repair triggers: share of evidence inside water (with a minimum amount so a single pier shed does not trigger).
BUILDING_SHARE, BUILDING_MIN = 0.10, 3
ROAD_SHARE, ROAD_MIN_M = 0.15, 200.0
# DEM refinement
SEA_DATUM_TOL_M = 2.0     # accepted offset of the measured sea level from the DEM datum zero
SEA_BAND_M = 1.5          # cells up to this far above the sea reference stay water candidates
FLAT_STD_M = 0.05         # local (5x5 cell) standard deviation of such a surface
GAP_CELLS = 3             # closing radius that fills the steps between merged flattened patches (cells)
MIN_WATER_M2 = 5000.0     # smaller water components are dropped
MAX_HOLE_M2 = 40000.0     # enclosed non-water holes up to this size inside water are filled if low (ships)
COAST_TOUCH_M = 30.0      # a water component must reach within this of a coastline
BRIDGE_CLEAR_M = 30.0     # buildings this close to a bridge road are bridge parts (towers, piers)
NON_LAND_BUILDINGS = {'houseboat', 'boathouse', 'bridge', 'pontoon', 'ship'}
NON_LAND_ROADS = {'ferry', 'pier'}


def _is_bridge(tags):
    return tags.get('bridge') not in (None, 'no') or tags.get('man_made') in {'bridge', 'pier', 'breakwater', 'groyne'}


def _road_tags(road):
    return road.get('tags') or {}


def land_evidence(scene, bounds):
    """(building polygons, road lines) that are mapped on land, clipped to bounds."""
    roads, bridges = [], []
    for road in scene.get('roads', []):
        tags = _road_tags(road)
        pts = [p[:2] for p in road.get('points', [])]
        if len(pts) < 2:
            continue
        line = LineString(pts)
        if _is_bridge(tags) or tags.get('tunnel') not in (None, 'no') or tags.get('route') in NON_LAND_ROADS \
                or tags.get('highway') in NON_LAND_ROADS or tags.get('floating') == 'yes':
            if _is_bridge(tags):
                bridges.append(line)
            continue
        clipped = line.intersection(bounds)
        if not clipped.is_empty:
            roads.append(clipped)
    bridge_zone = unary_union(bridges).buffer(BRIDGE_CLEAR_M) if bridges else None
    buildings = []
    for b in scene.get('buildings', []):
        tags = b.get('tags') or {}
        fp = b.get('footprint') or []
        if len(fp) < 3 or tags.get('building') in NON_LAND_BUILDINGS or _is_bridge(tags) or tags.get('floating') == 'yes':
            continue
        poly = Polygon([p[:2] for p in fp])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or not bounds.intersects(poly):
            continue
        if bridge_zone is not None and bridge_zone.intersects(poly):
            continue
        buildings.append(poly)
    return buildings, roads


def audit(water, bounds, buildings, roads):
    """Share of mapped land evidence that sits inside the water geometry."""
    water = water if water is not None else Polygon()
    prepared = water.buffer(0) if not water.is_valid else water
    shapely.prepare(prepared)
    in_b = sum(1 for p in buildings if prepared.contains(p.representative_point()))
    road_m = sum(r.length for r in roads)
    road_in = sum(r.intersection(prepared).length for r in roads) if not prepared.is_empty else 0.0
    return {'water_fraction': round(prepared.intersection(bounds).area / bounds.area, 4) if bounds.area else 0.0,
            'buildings': len(buildings), 'buildings_in_water': in_b,
            'road_m': round(road_m, 1), 'road_in_water_m': round(road_in, 1)}


def suspicious(a):
    reasons = []
    if a['buildings_in_water'] >= BUILDING_MIN and a['buildings_in_water'] > BUILDING_SHARE * max(1, a['buildings']):
        reasons.append(f"{a['buildings_in_water']}/{a['buildings']} buildings inside water")
    if a['road_in_water_m'] >= ROAD_MIN_M and a['road_in_water_m'] > ROAD_SHARE * max(1.0, a['road_m']):
        reasons.append(f"{a['road_in_water_m']:.0f}/{a['road_m']:.0f} m of road inside water")
    return reasons


def _dem(terrain):
    if not terrain or 'heights_m' not in terrain:
        return None
    z = np.asarray(terrain['heights_m'], dtype=np.float64).reshape(terrain['height'], terrain['width'])
    return z + float(terrain.get('origin_source_elevation_m', 0.0))


def _transform(terrain, step):
    """Affine (rasterio) for a grid subsampled by step; row 0 is north, pixel centres on DEM samples."""
    from rasterio.transform import Affine
    dx = (terrain['east_m'] - terrain['west_m']) / (terrain['width'] - 1)
    dy = (terrain['north_m'] - terrain['south_m']) / (terrain['height'] - 1)
    return Affine(dx * step, 0, terrain['west_m'] - dx * step / 2, 0, -dy * step, terrain['north_m'] + dy * step / 2), dx * step, dy * step


def dem_refine(terrain, prior_water, coast_lines, buildings, roads, bounds, cell_m=2.0):
    """Coastline water restricted to near-sea-level DEM cells without mapped land features; None if not possible."""
    from rasterio import features
    from scipy import ndimage
    dem = _dem(terrain)
    if dem is None or prior_water.is_empty:
        return None, {}
    dx = (terrain['east_m'] - terrain['west_m']) / (terrain['width'] - 1)
    step = max(1, int(round(cell_m / dx)))
    z = dem[::step, ::step]
    tr, px, py = _transform(terrain, step)
    shape_ = z.shape
    prior = features.rasterize([(prior_water, 1)], out_shape=shape_, transform=tr, fill=0, dtype='uint8').astype(bool)
    if prior.sum() < 10:
        return None, {}
    zp = z[prior]
    # The pipeline puts the sea at the source datum's zero (coast.water_surface_local_m); the measured flattened level
    # inside the coastline water is used when it is plausibly mean sea level (|z| <= 2 m), else the datum zero
    # (a wholly wrong partition then cannot declare 4 m-high land to be the sea surface).
    measured = float(np.percentile(zp, 10))
    sea_ref = measured if abs(measured) <= SEA_DATUM_TOL_M else 0.0
    limit = sea_ref + SEA_BAND_M
    land_geoms = [(p.buffer(3.0), 1) for p in buildings]
    for r in roads:
        land_geoms.append((r.buffer(4.0), 1))
    land = features.rasterize(land_geoms, out_shape=shape_, transform=tr, fill=0, dtype='uint8').astype(bool) if land_geoms else np.zeros(shape_, bool)
    low = z <= limit
    mean = ndimage.uniform_filter(z, 5); var = np.maximum(ndimage.uniform_filter(z * z, 5) - mean * mean, 0)
    flat_sea = low & (np.sqrt(var) <= FLAT_STD_M)
    water = ((prior & low) | (~prior & flat_sea)) & ~land
    cell_area = px * py
    st = ndimage.generate_binary_structure(2, 1)
    water = ndimage.binary_opening(water, st, iterations=2)
    water = ndimage.binary_closing(water, st, iterations=2) & (prior | flat_sea) & ~land
    # fill small enclosed holes that are still low (ships / pontoons on low hydro-flattened water)
    holes = ndimage.binary_fill_holes(water) & ~water
    lab, n = ndimage.label(holes)
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * cell_area
        med = ndimage.median(z, lab, index=np.arange(1, n + 1))
        fill_ids = np.arange(1, n + 1)[(sizes <= MAX_HOLE_M2) & (np.asarray(med) <= limit)]
        water |= np.isin(lab, fill_ids) & ~land
    # keep components large enough and connected to a coastline
    lab, n = ndimage.label(water)
    coast_zone = unary_union(coast_lines).buffer(COAST_TOUCH_M) if coast_lines else None
    keep = np.zeros(n + 1, bool)
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * cell_area
        touch = features.rasterize([(coast_zone, 1)], out_shape=shape_, transform=tr, fill=0, dtype='uint8').astype(bool) if coast_zone is not None else np.ones(shape_, bool)
        touch |= prior & low
        big = np.zeros(n + 1, bool); big[1:] = sizes >= MIN_WATER_M2
        keep[np.unique(lab[touch & (lab > 0)])] = True
        keep &= big
        # flattened levels from different DEM projects meet in a sloped step (high local variance there): a flat
        # component joins the kept water when both lie in one connected near-sea-level region free of mapped land
        reg, nr = ndimage.label(low & ~land, st)
        kept_regions = np.zeros(nr + 1, bool); kept_regions[np.unique(reg[keep[lab] & (reg > 0)])] = True; kept_regions[0] = False
        comp_region = np.zeros(n + 1, int)
        rows = (lab > 0) & (reg > 0)
        comp_region[lab[rows]] = reg[rows]
        keep |= big & kept_regions[comp_region]
        keep[0] = False
    water = keep[lab]
    water |= ndimage.binary_closing(water, st, iterations=GAP_CELLS) & low & ~land
    polys = [shape(g) for g, v in features.shapes(water.astype('uint8'), mask=water, transform=tr, connectivity=4) if v == 1]
    geom = unary_union(polys).simplify(min(px, py) * 0.75).buffer(0).intersection(bounds) if polys else Polygon()
    stats = {'sea_reference_m': round(sea_ref, 3), 'sea_measured_m': round(measured, 3), 'sea_band_m': SEA_BAND_M, 'cell_m': round(px, 3),
             'prior_cells': int(prior.sum()), 'low_share_of_prior': round(float((prior & low).sum()) / max(1, int(prior.sum())), 4),
             'land_feature_cells_in_prior': int((prior & land).sum()),
             'flat_sea_cells_outside_prior': int((~prior & flat_sea & ~land).sum())}
    return geom, stats


def _polys(geometry):
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [orient(geometry, sign=1)]
    return [orient(g, sign=1) for g in getattr(geometry, 'geoms', []) if g.geom_type == 'Polygon' and g.area > 1.0]


def check_and_repair(scene, bounds, coast_lines, land, water, error):
    """Return (land_polys, water_polys, error, report). land/water are lists of polygons from classify_coast."""
    if not coast_lines:
        return land, water, error, None
    buildings, roads = land_evidence(scene, bounds)
    before = audit(unary_union(water) if water else Polygon(), bounds, buildings, roads)
    reasons = suspicious(before) if not error else [f'coastline partition failed: {error}']
    report = {'version': 1, 'before': before, 'triggered': bool(reasons), 'reasons': reasons}
    if not reasons:
        return land, water, error, report
    attempts = []
    # 1. length-weighted side vote of every coastline segment
    from prepare_water_v2 import classify_marine
    vote = classify_marine(bounds, coast_lines)
    if vote is not None and not vote[1].is_empty:
        va = audit(vote[1], bounds, buildings, roads)
        attempts.append({'method': 'segment_vote', **va})
        vote_ok = not suspicious(va) and not vote[0].is_empty
        prior = vote[1]
    else:
        vote_ok = False
        prior = unary_union(water) if water else Polygon()
    # 2. DEM refinement of the coastline water
    geom, stats = dem_refine(scene.get('terrain'), prior, coast_lines, buildings, roads, bounds)
    if geom is not None and not geom.is_empty:
        da = audit(geom, bounds, buildings, roads)
        attempts.append({'method': 'dem_refine', **da, **stats})
        landg = bounds.difference(geom)
        if not suspicious(da) and not landg.is_empty:
            report.update(method='dem_refine', after=da, attempts=attempts)
            return _polys(landg), _polys(geom), None, report
    if vote_ok:
        report.update(method='segment_vote', after=va, attempts=attempts)
        return _polys(vote[0]), _polys(vote[1]), None, report
    report.update(method=None, after=None, attempts=attempts,
                  note='repair failed; coast left unresolved rather than flooding mapped land')
    return [], [], error or 'Coastline water contradicts mapped land features and could not be repaired', report
