"""MIT: bounded, location-independent open-ocean scene preparation.

No coast/land/imagery is borrowed from another scene. ETOPO reads use only
small raster windows over HTTP ranges. Prescribed depth is a separate explicit
mode, never an automatic replacement for unavailable or terrestrial source data.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
import urllib.request

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from download_cache import DownloadCache
from prepare_scene import local_point

ROOT = Path(__file__).resolve().parents[1]
ETOPO_ROOT = 'https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/'
ETOPO_METADATA = 'https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ngdc.mgg.dem%3Aetopo_2022/html'
ETOPO_LICENSE = 'https://creativecommons.org/publicdomain/zero/1.0/'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(latitude, longitude, radius, depth, context_radius, grid, water_step):
    vals = (latitude, longitude, radius, depth, context_radius, water_step)
    if not all(math.isfinite(x) for x in vals):
        raise ValueError('All coordinates, dimensions and depth must be finite')
    if not -85 <= latitude <= 85 or not -180 <= longitude <= 180:
        raise ValueError('Latitude must be -85..85, longitude -180..180')
    if not 250 <= radius <= 10000 or not 20 <= depth <= 11000:
        raise ValueError('Radius must be250..10000m; depth20..11000m')
    if not radius + 200 <= context_radius <= 40000:
        raise ValueError('Display context must extend at least200m beyond core, up to40000m')
    if not isinstance(grid, int) or not 17 <= grid <= 257:
        raise ValueError('Bathymetry grid must have17..257 samples per axis')
    if not 8 <= water_step <= 128 or (math.ceil(2 * radius / water_step) + 1) ** 2 > 250000:
        raise ValueError('Water step8..128m and at most250000 base vertices')


def geographic_nodes(latitude, longitude, radius, size):
    east_per_deg = local_point(latitude, longitude + 1, latitude, longitude, None)[0]
    north_per_deg = local_point(latitude + 1, longitude, latitude, longitude, None)[1]
    x, y = np.meshgrid(np.linspace(-radius, radius, size), np.linspace(radius, -radius, size))
    return latitude + y / north_per_deg, (longitude + x / east_per_deg + 180) % 360 - 180


def etopo_tile(latitude, longitude):
    """NOAA15-degree tile names encode the north-west corner."""
    north = min(90, math.floor(latitude / 15) * 15 + 15)
    west = math.floor(longitude / 15) * 15
    ns = ('N' if north >= 0 else 'S') + f'{abs(north):02d}'
    ew = ('E' if west >= 0 else 'W') + f'{abs(west):03d}'
    return f'ETOPO_2022_v1_15s_{ns}{ew}_surface.tif'


def etopo_window(latitude, longitude, radius, size, cache_gib):
    import rasterio
    from rasterio.windows import Window
    lat, lon = geographic_nodes(latitude, longitude, radius, size)
    request = dict(model='noaa_etopo2022_window_v1', latitude=latitude,
                   longitude=longitude, radius_m=radius, size=size, interpolation='bilinear')
    key = 'truthtracks://open-ocean-bathymetry/' + hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    cache = DownloadCache(ROOT / 'data/cache/http', int(cache_gib * 1024 ** 3))
    try:
        hit = cache.get(key)
        if hit:
            with np.load(hit[0]) as packed:
                return np.array(packed['elevation_m']), hit[1], hit[0].read_bytes()
        groups = {}
        for i, (a, b) in enumerate(zip(lat.flat, lon.flat)):
            groups.setdefault(etopo_tile(float(a), float(b)), []).append(i)
        result = np.full(lat.shape, np.nan, dtype=np.float64)
        sources = []
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif',
                          GDAL_HTTP_CONNECTTIMEOUT='5', GDAL_HTTP_TIMEOUT='20', GDAL_HTTP_MAX_RETRY='0'):
            for name, indices in sorted(groups.items()):
                url = ETOPO_ROOT + name
                # Fail closed if the server no longer supports bounded range reads.
                with urllib.request.urlopen(urllib.request.Request(url, headers={'Range': 'bytes=0-15',
                        'User-Agent': 'TruthTracks/1.0 bounded ocean preparation'}), timeout=20) as response:
                    if response.status != 206 or not response.headers.get('Content-Range', '').startswith('bytes 0-15/'):
                        raise ValueError('NOAA source did not honor the bounded HTTP range request')
                    if len(response.read(17)) != 16:
                        raise ValueError('Unexpected NOAA range response length')
                ii = np.asarray(indices, dtype=int)
                with rasterio.open(url) as src:
                    if src.count != 1 or not np.allclose(src.res, (1 / 240, 1 / 240)) or not src.is_tiled:
                        raise ValueError('Unexpected NOAA source grid or non-tiled raster')
                    cols, rows = (~src.transform) * (lon.ravel()[ii], lat.ravel()[ii])
                    cols -= .5
                    rows -= .5
                    left = max(0, int(np.floor(cols.min())) - 1)
                    top = max(0, int(np.floor(rows.min())) - 1)
                    right = min(src.width, int(np.ceil(cols.max())) + 2)
                    bottom = min(src.height, int(np.ceil(rows.max())) + 2)
                    window = Window(left, top, right - left, bottom - top)
                    if window.width * window.height > 65536:
                        raise ValueError('Bounded NOAA native window exceeds65536 pixels')
                    data = src.read(1, window=window, masked=True).filled(np.nan).astype(np.float64)
                    if not np.isfinite(data).all():
                        raise ValueError('NOAA window contains nodata; prescribed mode must be selected explicitly')
                    result.ravel()[ii] = map_coordinates(data, [rows - top, cols - left], order=1, mode='nearest', prefilter=False)
                    sources.append(dict(url=url, source_crs=str(src.crs), source_resolution_degrees=list(src.res),
                        native_window=[left, top, right - left, bottom - top], native_window_sha256=hashlib.sha256(data.astype('<f8').tobytes()).hexdigest(),
                        source_dimensions=[src.width, src.height], source_window_minmax_m=[float(data.min()), float(data.max())]))
        if not np.isfinite(result).all():
            raise ValueError('Incomplete NOAA coverage')
        meta = dict(provider='NOAA NCEI ETOPO2022', sources=sources, license='CC0-1.0', license_url=ETOPO_LICENSE,
                    metadata_url=ETOPO_METADATA, citation='NOAA NCEI2022 ETOPO2022, doi:10.25921/fd45-gt74; accessed' + dt.date.today().isoformat(),
                    vertical_datum='EGM2008 geoid-referenced model elevation; no NAVD88 conversion', native_spacing_arcsec=15,
                    resampling='Bilinear in geographic source grid; half-cell edge clamps at15-degree tile seams',
                    source_status='global_composite_not_contemporary_local_survey', request_parameters=request,
                    limitations='Not for navigation. Finer bathymetric surveys may exist; this bounded global baseline is not highest available regional survey resolution.')
        packed = io.BytesIO()
        np.savez_compressed(packed, elevation_m=result)
        path, meta = cache.put(key, packed.getvalue(), meta)
        return result, meta, path.read_bytes()
    finally:
        cache.close()


def regular_mesh(extent, step):
    n = math.ceil(2 * extent / step) + 1
    xx, yy = np.meshgrid(np.linspace(-extent, extent, n), np.linspace(-extent, extent, n))
    vertices = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(n * n)))
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
    faces = np.vstack((np.column_stack((a, a + 1, a + n)), np.column_stack((a + 1, a + n + 1, a + n))))
    return vertices, faces.astype(np.uint32)


def save_context_mesh(path, vertices, faces, fade):
    records = np.column_stack((vertices, fade)).astype('<f4')
    path.write_bytes(struct.pack('<4sIII', b'TTC1', 1, len(vertices), faces.size) + records.tobytes() + faces.astype('<u4').tobytes())
    return dict(file=path.relative_to(ROOT).as_posix(), sha256=digest(path), bytes=path.stat().st_size,
                vertices=len(vertices), triangles=len(faces))


def context_mesh(radius, outer, latitude):
    # Square-ring strips share the exact inner boundary. No triangulation of a
    # hidden land mesh or raster, no geometry within the navigable core.
    rings = np.unique(np.r_[radius, np.arange(radius + 500, outer, 500), outer])
    count = max(64, math.ceil(8 * outer / 500))
    # Points equally spaced around a square perimeter; four exact corners.
    count = int(math.ceil(count / 4) * 4)
    u = np.arange(count // 4) / (count // 4)
    boundary = np.vstack((np.column_stack((-1 + 2 * u, np.full_like(u, -1))),
                          np.column_stack((np.full_like(u, 1), -1 + 2 * u)),
                          np.column_stack((1 - 2 * u, np.full_like(u, 1))),
                          np.column_stack((np.full_like(u, -1), 1 - 2 * u))))
    vertices = np.zeros((len(rings) * count, 3))
    for i, distance in enumerate(rings):
        vertices[i * count:(i + 1) * count, :2] = boundary * distance
    a = np.arange((len(rings) - 1) * count, dtype=np.uint32)
    b = (a // count) * count + (a + 1) % count
    # First triangle crosses from inner ring to outer ring with ENU CCW winding.
    faces = np.vstack((np.column_stack((a, a + count, b)), np.column_stack((b, a + count, b + count))))
    phi = math.radians(latitude)
    e2 = 6.69437999014e-3
    n = 6378137 / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    m = 6378137 * (1 - e2) / (1 - e2 * math.sin(phi) ** 2) ** 1.5
    distance = np.max(np.abs(vertices[:, :2]), axis=1) - radius
    blend = np.clip(distance / 500, 0, 1)
    blend = blend * blend * (3 - 2 * blend)
    vertices[:, 2] = -blend * (vertices[:, 0] ** 2 / (2 * n) + vertices[:, 1] ** 2 / (2 * m))
    return vertices, faces.astype(np.uint32)


def prepare(name, latitude, longitude, radius=4000., depth=2000., mode='etopo',
            context_radius=40000., grid=65, water_step=32., cache_gib=2.):
    validate(latitude, longitude, radius, depth, context_radius, grid, water_step)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError('Name must contain letters, digits, underscores or hyphens')
    if mode not in ('etopo', 'prescribed'):
        raise ValueError('Unknown bathymetry mode')
    if not math.isfinite(cache_gib) or cache_gib <= 0:
        raise ValueError('Cache budget must be positive and finite')
    if mode == 'etopo':
        bottom, source, _ = etopo_window(latitude, longitude, radius, grid, cache_gib)
    else:
        bottom = np.full((grid, grid), -depth, dtype=np.float64)
        source = dict(provider='Original parametric flat seabed', license='MIT',
            source_status='prescribed_unmeasured', prescribed_depth_m=depth,
            vertical_datum='Prescribed zero water plane; no surveyed geodetic/tidal datum',
            limitations='Coordinates locate the scenario only. This bathymetry is not the actual location or a measured survey.')
    if not np.isfinite(bottom).all() or np.max(bottom) >= -20 or np.min(bottom) < -11000:
        raise ValueError('Open-ocean fixture requires all source samples20..11000m underwater; never remove real land or shallow banks')
    config = dict(name=name, latitude=latitude, longitude=longitude, radius_m=radius,
                  depth_mode=mode, prescribed_depth_m=depth if mode == 'prescribed' else None,
                  context_radius_m=context_radius, grid=grid, water_step_m=water_step)
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode() + bottom.astype('<f8').tobytes()).hexdigest()[:20]
    folder = ROOT / 'data/surroundings' / ('open_ocean_' + key)
    folder.mkdir(parents=True, exist_ok=True)
    raster = ROOT / 'data/rasters' / ('open_ocean_' + key + '.npz')
    raster.parent.mkdir(parents=True, exist_ok=True)
    # Existing fleet loader's legacy key is a container API, not a datum claim.
    np.savez_compressed(raster, navd88_m=bottom, elevation_m=bottom)
    datum = source['vertical_datum']
    terrain = dict(width=grid, height=grid, west_m=-radius, east_m=radius, south_m=-radius, north_m=radius,
        heights_m=bottom.ravel().tolist(), origin_source_elevation_m=0, vertical_datum=datum,
        material='/Engine/EngineMaterials/DefaultMaterial.DefaultMaterial', dem_source=source,
        sample_spacing_m=[2 * radius / (grid - 1)] * 2, resolution_status='Simulation sample grid; source resolution is retained in dem_source, no new measured detail')
    v, faces = regular_mesh(radius, water_step)
    edge_distance = radius - np.max(np.abs(v[:, :2]), axis=1)
    fade = np.clip(edge_distance / 64., 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    polygon = [[-radius, -radius, 0], [radius, -radius, 0], [radius, radius, 0], [-radius, radius, 0], [-radius, -radius, 0]]
    scene = dict(schema_version=1, name=name, origin=dict(latitude=latitude, longitude=longitude, altitude_m=0, vertical_datum=datum),
        radius_m=radius, coordinate_frame='Local east,north,up metres; geographic origin from CLI; bounded WGS84 curvature approximation',
        source=dict(provider='Original open-ocean scene generator with bounded ' + source['provider'], license=source['license'],
                    generator='tools/prepare_open_ocean.py', generator_sha256=digest(__file__), request_parameters=config,
                    raw_sha256=digest(raster)),
        # Native optional vegetation is an object with instances, never an
        # array (TruthSceneValidation.h). An all-water scene needs no layer.
        roads=[], buildings=[], natural_areas=[], landuse=[],
        terrain=terrain,
        coast=dict(status='resolved', diagnostic=None, land_polygons=[], water_polygons=[polygon], water_regions=[dict(exterior=polygon, holes=[])],
            source='Entire requested simulation rectangle verified submerged by selected source; boundary is a clipping extent, not a coastline',
            water_surface_local_m=0, vertical_limitations='Fixed zero model plane. Use static-water; no tide or geoid-to-tide conversion is claimed.'),
        water_surfaces=dict(version=1, vertices=v.tolist(), triangles=faces.ravel().tolist(), shore_fade=fade.tolist(),
            source='Original regular all-water mesh, adaptively refined by native coastal renderer', area_m2=4 * radius * radius,
            grid_step_m=2 * radius / (int(math.ceil(2 * radius / water_step)))),
        terrain_bathymetry=dict(schema_version=1, vertex_overrides=[], generator='original_open_ocean_scene_v1',
            file=raster.relative_to(ROOT).as_posix(), sha256=digest(raster), source=source,
            depth_range_model_m=[float(-bottom.max()), float(-bottom.min())],
            legacy_array_key='navd88_m retained for fleet loader compatibility; actual datum is in source.vertical_datum',
            limitations='Same bounded raster and terrain heights; no invented fine detail or clamping of land samples'),
        open_ocean=dict(version=1, scenario='open_water_no_land', source_status=source['source_status'],
            core_wave_boundary_fade_m=64, datum=datum, static_water_required=True,
            limitations='Display ocean context assumes no visible land beyond core. Only the core source window was queried; distant land/shore absence is not verified. No real-world navigation use.'),
        limitations=['Open-ocean simulation fixture; not a regional coast/land scene.',
            'Wave/ship models retain their own deep-water and hydrodynamic approximation limits.',
            'Bathymetry is a global composite or explicitly prescribed mode, not a contemporary local survey.'])
    blank = folder / 'unused_land_color.png'
    Image.new('RGB', (1, 1), (30, 40, 45)).save(blank)
    empty = np.empty((0, 3)); empty_faces = np.empty((0, 3), dtype=np.uint32)
    cv, cf = context_mesh(radius, context_radius, latitude)
    mesh_info = {}
    for kind in ('land', 'water', 'water_native', 'seabed'):
        vv, ff = (cv, cf) if kind.startswith('water') else (empty, empty_faces)
        mesh_info[kind] = save_context_mesh(folder / (kind + '.bin'), vv, ff, np.zeros(len(vv)))
    extent = dict(west_m=-context_radius, east_m=context_radius, south_m=-context_radius, north_m=context_radius)
    scene['surroundings'] = dict(schema_version=1, radius_m=context_radius, grid_spacing_m=500, latitude=latitude, longitude=longitude,
        core_bounds_m=[-radius, -radius, radius, radius], origin_altitude_m=0, water_base_absolute_m=0, display_only=True,
        coordinate_model='Original square-ring display water, WGS84 directional second-order curvature blended over500m outside core',
        native_water_overlap=dict(width_m=0, maximum_submergence_m=0, taper_width_m=1, purpose='Runtime core boundary is shared; no authored native water body is required'),
        source=dict(provider='Original parametric all-water display context; no satellite imagery or land data', license='MIT', generator_sha256=digest(__file__)),
        imagery_file=blank.relative_to(ROOT).as_posix(), imagery_sha256=digest(blank), imagery_extent_m=extent,
        collar_imagery_file=blank.relative_to(ROOT).as_posix(), collar_imagery_sha256=digest(blank), collar_imagery_extent_m=extent,
        meshes=mesh_info, audit=dict(passed=True, land_vertices=0, seabed_vertices=0, core_scene_unchanged=True),
        limitations=['Outer water is display-only curved geometry with shared optical normals and zero physical displacement.',
            'No distant land is generated or geographically verified; this is an explicit unobstructed-ocean scenario.',
            'The1px neutral image only satisfies the unused land-material API; no land triangles are emitted.'])
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='open_ocean_storm')
    parser.add_argument('--latitude', type=float, default=47.5)
    parser.add_argument('--longitude', type=float, default=-125.)
    parser.add_argument('--radius', type=float, default=4000.)
    parser.add_argument('--depth', type=float, default=2000., help='Only prescribed mode: metres below fixed zero water plane')
    parser.add_argument('--bathymetry', choices=['etopo', 'prescribed'], default='etopo')
    parser.add_argument('--context-radius', type=float, default=40000.)
    parser.add_argument('--grid', type=int, default=65)
    parser.add_argument('--water-step', type=float, default=32.)
    parser.add_argument('--cache-gib', type=float, default=2.)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/open_ocean_scene_preparation.json')
    args = parser.parse_args()
    scene = prepare(args.name, args.latitude, args.longitude, args.radius, args.depth, args.bathymetry,
                    args.context_radius, args.grid, args.water_step, args.cache_gib)
    output = args.output or ROOT / 'data/scenes' / (args.name + '.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scene, separators=(',', ':')) + '\n', encoding='utf-8')
    report = dict(passed=True, scene=str(output), sha256=digest(output), scene_bytes=output.stat().st_size,
        source=scene['terrain_bathymetry']['source'], origin=scene['origin'], radius_m=scene['radius_m'],
        depth_range_m=scene['terrain_bathymetry']['depth_range_model_m'],
        context_radius_m=scene['surroundings']['radius_m'], context_meshes=scene['surroundings']['meshes'],
        core_water_vertices=len(scene['water_surfaces']['vertices']), core_water_triangles=len(scene['water_surfaces']['triangles']) // 3,
        roads=0, buildings=0, land_polygons=0, native_validation_pending=True,
        limitations=scene['limitations'] + scene['surroundings']['limitations'],
        integration='Use run_dataset_export --scene' + args.name + ' --runtime --static-water --spectral-ocean; prepare_fleet accepts the verified raster and resolved water polygon.')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('source', 'context_meshes')}, indent=2))


if __name__ == '__main__':
    main()
