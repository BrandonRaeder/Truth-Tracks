"""Original MIT. Validated display-context solids for generic people placement.

This adds conservative XY obstacles, never a new walking surface or road route.
Courtyard holes remain holes; a 30 cm wall clearance shrinks their usable area.
"""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct

import numpy as np
import shapely
from shapely.geometry import Polygon

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
LIMIT = 48*1024*1024
SHA = re.compile(r'[0-9a-f]{64}')


def need(ok, message):
    if not ok:
        raise ValueError('People context obstacles: '+message)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dependency(spec, prefix, root):
    need(isinstance(spec, dict), 'missing dependency declaration')
    name, expected = spec.get('file'), spec.get('sha256')
    need(isinstance(name, str) and '\\' not in name and ':' not in name, 'invalid relative dependency path')
    relative = PurePosixPath(name)
    need(not relative.is_absolute() and '..' not in relative.parts and relative.as_posix() == name
         and name.startswith(prefix+'/'), 'dependency leaves its data namespace')
    need(isinstance(expected, str) and SHA.fullmatch(expected), 'invalid SHA-256')
    root = Path(root).resolve(); path = (root/name).resolve()
    need(path.is_relative_to(root/prefix) and path.is_file(), 'dependency missing or escapes data namespace')
    size = path.stat().st_size
    need(2 <= size <= LIMIT, 'dependency exceeds 48 MiB bound')
    data = path.read_bytes(); actual = hashlib.sha256(data).hexdigest()
    need(actual == expected, 'dependency SHA-256 mismatch: '+name)
    if 'bytes' in spec:
        need(type(spec['bytes']) is int and spec['bytes'] == len(data), 'dependency byte count mismatch')
    return data, dict(file=name, sha256=actual, bytes=len(data))


def validate_land(data, spec):
    need(len(data) >= 16, 'short land mesh')
    magic, version, vertices, indices = struct.unpack_from('<4sIII', data)
    need(magic == b'TTC1' and version == 1 and vertices > 0 and indices > 0 and indices % 3 == 0,
         'unsupported land mesh header')
    need(len(data) == 16+vertices*16+indices*4, 'land mesh length mismatch')
    v = np.frombuffer(data, '<f4', count=vertices*4, offset=16).reshape(-1,4)
    f = np.frombuffer(data, '<u4', count=indices, offset=16+vertices*16)
    need(np.isfinite(v).all() and int(f.max()) < vertices, 'invalid land mesh vertices/indices')
    if 'vertices' in spec:
        need(spec['vertices'] == vertices, 'land vertex count mismatch')
    if 'triangles' in spec:
        need(spec['triangles'] == indices//3, 'land triangle count mismatch')


def context_building_obstacles(scene, *, root=ROOT):
    """Return buffered context polygons and the exact immutable dependency proof.

    Matches the installed native context origin/schema/land binding. A declared
    malformed dependency refuses preparation, instead of silently ignoring walls.
    No-context scenes return no obstacles and preserve the existing support path.
    """
    surroundings = scene.get('surroundings', {})
    need(isinstance(surroundings, dict), 'invalid surroundings declaration')
    if 'features' not in surroundings:
        return [], dict(schema_version=1, enabled=False, buildings=0, courtyard_holes=0)
    spec = surroundings['features']
    need(isinstance(spec, dict) and spec.get('schema_version') == 1, 'unsupported context specification')
    raw, feature_receipt = dependency(spec, 'data/context_features', root)
    try:
        data = json.loads(raw, parse_constant=lambda v: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
    except (ValueError, UnicodeError) as error:
        raise ValueError('People context obstacles: invalid context JSON') from error
    need(isinstance(data, dict) and data.get('schema_version') == 1 and data.get('display_only') is True,
         'unsupported display-context schema')
    origin = scene.get('origin', {})
    for name, key, tolerance in (('latitude','latitude',1e-8), ('longitude','longitude',1e-8),
                                 ('origin_altitude_m','altitude_m',1e-5)):
        expected, actual = origin.get(key), data.get(name)
        need(number(expected) and number(actual) and abs(expected-actual) <= tolerance,
             'context origin mismatch: '+name)
    need(number(data.get('radius_m')) and 1000 <= data['radius_m'] <= 5000, 'context radius out of bounds')
    buildings, trees = data.get('buildings'), data.get('trees')
    need(isinstance(buildings, list) and len(buildings) <= 30000
         and isinstance(trees, list) and len(trees) <= 120000, 'context collection bounds')
    if 'buildings' in spec:
        need(type(spec['buildings']) is int and spec['buildings'] == len(buildings), 'context building count mismatch')
    land_spec = surroundings.get('meshes', {}).get('land')
    land, land_receipt = dependency(land_spec, 'data/surroundings', root)
    need(isinstance(data.get('source'), dict) and data['source'].get('land_mesh_sha256') == land_receipt['sha256'],
         'context was prepared against a different land mesh')
    validate_land(land, land_spec)
    result, seen, holes = [], set(), 0
    for building in buildings:
        need(isinstance(building, dict), 'non-object building')
        identity = building.get('id')
        need(isinstance(identity, str) and 0 < len(identity) <= 256 and identity not in seen, 'invalid/duplicate building ID')
        seen.add(identity)
        rings = building.get('wall_rings')
        need(isinstance(rings, list) and 1 <= len(rings) <= 300, 'missing/oversized wall rings: '+identity)
        xy = []
        for ring in rings:
            need(isinstance(ring, list) and 3 <= len(ring) <= 20000, 'invalid wall ring: '+identity)
            for vertex in ring:
                need(isinstance(vertex, list) and len(vertex) == 4 and all(number(x) and abs(x) <= 50000 for x in vertex)
                     and vertex[2] < vertex[3], 'invalid wall vertex: '+identity)
            xy.append([vertex[:2] for vertex in ring])
        polygon = Polygon(xy[0], xy[1:])
        need(polygon.is_valid and not polygon.is_empty and polygon.area > 0, 'invalid courtyard topology: '+identity)
        result.append(polygon.buffer(.3)); holes += len(xy)-1
    return result, dict(schema_version=1, enabled=True, features=feature_receipt, land_mesh=land_receipt,
        buildings=len(result), courtyard_holes=holes, wall_clearance_m=.3,
        policy='All admitted context building XY solids conservatively blocked, including raised structures; courtyard holes preserved. No walkable surface or route inferred.')
