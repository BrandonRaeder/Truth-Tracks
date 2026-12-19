"""Original MIT additive, fixed-peg motorcycle rider/visual fixture preparation.

Produces vehicle-local human landmarks and a separate explicit-clock bike root
track supported by the native ground visual's sampled road-plane model. It is
not a balanced two-wheel, tyre-force, suspension or articulated-wheel model.
Existing human generators, clips, catalogs and downloaded assets are unchanged.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from shapely.geometry import LineString, Polygon

from human_motion import Body
from prepare_human_fixture import ASSET_PATH
from prepare_human_population_clip import appearance
from rider_asset_profiles import profile_rider_pose, validate_profile

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ['ankle_left', 'ankle_right', 'elbow_left', 'elbow_right', 'hand_left', 'hand_right', 'head',
          'hip_left', 'hip_right', 'knee_left', 'knee_right', 'neck', 'pelvis', 'shoulder_left', 'shoulder_right']


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def receipt(path):
    path = Path(path).resolve()
    return dict(file=path.relative_to(ROOT).as_posix(), sha256=sha(path), bytes=path.stat().st_size)


def project_file(value):
    value = Path(value)
    if value.is_absolute() or '..' in value.parts:
        raise ValueError('Metadata requires safe project-relative file paths')
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError('Missing or escaped project evidence file')
    return path


def unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if not np.isfinite(v).all() or length < 1e-12:
        raise ValueError('Degenerate road support direction')
    return v / length


def support_frame(flat, along, across):
    flat = unit([flat[0], flat[1], 0.])
    left = np.array([-flat[1], flat[0], 0.])
    up = unit(np.array([0., 0., 1.]) - flat * along - left * across)
    forward = unit(flat + np.array([0., 0., along]))
    left = unit(np.cross(up, forward))
    return np.column_stack((unit(np.cross(left, up)), left, up))


def quaternion(matrix):
    """Proper FLU-to-ENU matrix to normalized XYZW quaternion."""
    m = np.asarray(matrix)
    if np.trace(m) > 0:
        s = math.sqrt(float(np.trace(m)) + 1.) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                      (m[1, 0] - m[0, 1]) / s, .25 * s])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1. + m[i, i] - m[j, j] - m[k, k]) * 2
        q = np.zeros(4); q[i] = .25 * s
        q[j] = (m[i, j] + m[j, i]) / s; q[k] = (m[i, k] + m[k, i]) / s
        q[3] = (m[k, j] - m[j, k]) / s
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


class RoadSupport:
    """SI port of RoadSurface.at + truthground::support; no terrain fallback.

    Native ContactRoad uses source double positions before float mesh upload.
    Asphalt's +4 cm offset and support's +5 mm reserve are kept distinct.
    """
    def __init__(self, asphalt):
        if not asphalt.get('baked_terrain_height'):
            raise ValueError('First rider fixture requires baked asphalt heights; no unverified terrain fallback')
        vertices = np.asarray(asphalt['vertices'], dtype=float)
        indices = np.asarray(asphalt['triangles'], dtype=int)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all() or not len(indices) or len(indices) % 3:
            raise ValueError('Invalid asphalt payload')
        if indices.min() < 0 or indices.max() >= len(vertices):
            raise ValueError('Asphalt index outside actual vertex payload')
        # Reproduce native metre->centimetre->metre arithmetic and offset.
        vertices = vertices.copy()
        vertices[:, 0] = (vertices[:, 0] * 100.) / 100.
        vertices[:, 1] = -((-vertices[:, 1] * 100.) / 100.)
        vertices[:, 2] = (vertices[:, 2] * 100. + 4.) / 100.
        self.triangles = []; self.cells = {}
        for source_index, tri in enumerate(vertices[indices.reshape(-1, 3)]):
            a, b, c = tri
            det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(det) < 1e-10: continue
            normal = unit(np.cross(b - a, c - a))
            if normal[2] < 0: normal = -normal
            if normal[2] < .1: continue
            index = len(self.triangles); self.triangles.append((tri, det, source_index))
            lo = np.floor(tri[:, :2].min(0) / 4.).astype(int); hi = np.floor(tri[:, :2].max(0) / 4.).astype(int)
            if np.prod(hi - lo + 1) > 1_000_000: raise ValueError('Unbounded source asphalt triangle')
            for x in range(lo[0], hi[0] + 1):
                for y in range(lo[1], hi[1] + 1): self.cells.setdefault((x, y), []).append(index)
        if not self.triangles: raise ValueError('No native-compatible asphalt triangles')

    def height(self, x, y, reference_z):
        nearest = math.inf; result = None
        for index in self.cells.get((math.floor(x / 4.), math.floor(y / 4.)), []):
            tri, det, source_index = self.triangles[index]; a, b, c = tri
            dx, dy = x - a[0], y - a[1]
            u = (dx * (c[1] - a[1]) - dy * (c[0] - a[0])) / det
            v = ((b[0] - a[0]) * dy - (b[1] - a[1]) * dx) / det
            if u < -1e-8 or v < -1e-8 or u + v > 1 + 1e-8: continue
            z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]); distance = abs(z - reference_z)
            if distance < nearest: nearest = distance; result = (float(z), source_index)
        if result is None: raise ValueError('Bike support footprint leaves prepared asphalt')
        return result

    def pose(self, position, tangent, dimensions, wheelbase=0.):
        position = np.array(position, dtype=float); forward = unit([tangent[0], tangent[1], 0.]); left = np.array([-forward[1], forward[0], 0.])
        x = wheelbase * .5 if wheelbase > 0 else dimensions[0] * .32
        y = dimensions[1] * .35
        if not .1 <= x <= 10 or not .08 <= y <= 3: raise ValueError('Invalid native support footprint')
        offsets = np.array([[x, y], [x, -y], [-x, -y], [-x, y]])
        first = [self.height(*(position + forward * dx + left * dy)[:2], position[2])[0] for dx, dy in offsets]
        along = (first[0] + first[1] - first[2] - first[3]) / (4 * x)
        across = (first[0] + first[3] - first[1] - first[2]) / (4 * y)
        matrix = support_frame(forward, along, across); z = []; triangles = []
        for dx, dy in offsets:
            offset = matrix @ np.array([dx, dy, 0.]); height, source_index = self.height(position[0] + offset[0], position[1] + offset[1], position[2])
            z.append(height - offset[2]); triangles.append(source_index)
        residual = max(z) - min(z)
        if not math.isfinite(residual) or residual >= .2: raise ValueError('Native sampled-plane residual exceeds its unchanged 0.20 m bound')
        position[2] = max(z) + .005
        return dict(position_enu_m=position.tolist(), quaternion_xyzw=quaternion(matrix).tolist(), support_residual_m=residual, support_triangle_indices=triangles)


def choose_route(scene, road, dimensions, wheelbase, duration, speed):
    travel = duration * speed; margin = max(3., dimensions[0]); candidates = []
    for route in scene.get('roads', []):
        tags = route.get('tags', {})
        if str(tags.get('bridge', 'no')) != 'no' or str(tags.get('tunnel', 'no')) != 'no' or str(tags.get('layer', '0')) != '0': continue
        if route.get('width_m', 0) < dimensions[1] + .8: continue
        for first, last in zip(route['points'], route['points'][1:]):
            a, b = np.asarray(first[:3], dtype=float), np.asarray(last[:3], dtype=float); delta = b - a; span = np.linalg.norm(delta[:2])
            if span < travel + margin * 2: continue
            along = delta / span; center = (a + b) / 2; start = center - along * travel / 2; end = center + along * travel / 2
            candidates.append((float(np.linalg.norm(center[:2])), str(route['id']), start, end, along))
    obstacles = [Polygon([p[:2] for p in b['footprint']]) for b in scene.get('buildings', [])]
    for _, identity, start, end, along in sorted(candidates, key=lambda x: (x[0], x[1]))[:128]:
        if any(p.intersects(LineString([start[:2] - along[:2] * margin, end[:2] + along[:2] * margin]).buffer(dimensions[1] / 2 + .2)) for p in obstacles): continue
        try:
            poses = [road.pose(start + (end - start) * u, along, dimensions, wheelbase) for u in np.linspace(0, 1, 97)]
            if max(p['support_residual_m'] for p in poses) > .04: continue
        except ValueError: continue
        return dict(schema_version=1, kind='straight_mapped_asphalt_fixture', mapped_road_id=identity,
                    start_enu_m=start.tolist(), end_enu_m=end.tolist(), speed_mps=speed,
                    scope='One straight prepared-road candidate with sampled support and building-footprint exclusion; no active traffic, balance, navigation, full swept-body or tyre-force certification.')
    raise ValueError('No safe short straight baked-asphalt candidate; another scene or explicit prepared route is required')


def package_snapshot(model, imported):
    folder = ROOT / 'Content/Vehicles/Shared' / model['id']
    files = sorted(folder.rglob('*.uasset'))
    if not files or any(not p.resolve().is_relative_to(folder.resolve()) for p in files) or len(files) > 2048 or sum(p.stat().st_size for p in files) > 512 * 1024 ** 2:
        raise ValueError('Missing or unbounded rider bike package snapshot')
    paths = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    expected = [imported['parts']['Body']['path']] + [s['material'] for s in imported['parts']['Body']['static_material_readback']]
    for virtual in expected:
        if not virtual.startswith('/Game/Vehicles/Shared/' + model['id'] + '/'):
            raise ValueError('Rider bike has an external unbound mesh/material package')
        relative = 'Content/' + virtual.removeprefix('/Game/').split('.')[0] + '.uasset'
        if relative not in paths: raise ValueError('Rider mesh/material package missing from actual snapshot')
    return paths


def prepare(scene_path, output, profiles_path, catalog_path, model_id='Ground_CRF450R2014', duration=4., sample_hz=120, speed=2., stature=1.75, seed=42, route_path=None):
    scene_path, output, profiles_path, catalog_path = map(lambda p: Path(p).resolve(), (scene_path, output, profiles_path, catalog_path))
    if output.exists() or not output.is_relative_to(ROOT / 'Saved'):
        raise ValueError('Use a new isolated Saved output directory')
    if not .1 <= duration <= 30 or sample_hz not in {60, 120} or abs(duration * sample_hz - round(duration * sample_hz)) > 1e-8:
        raise ValueError('Bounded exact-duration 60/120 Hz fixture required')
    if not math.isfinite(speed) or not 0 < speed <= 5 or not 1.6 <= stature <= 2.0 or type(seed) is not int:
        raise ValueError('Motorcycle fixed-peg fixture requires positive speed up to5 m/s and tested adult stature1.6..2.0 m')
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', model_id):
        raise ValueError('Explicit bounded model identity required')
    for path in (scene_path, profiles_path, catalog_path):
        if not path.is_relative_to(ROOT) or not path.is_file(): raise ValueError('Inputs must be existing project files')
    scene = json.loads(scene_path.read_bytes()); profiles = json.loads(profiles_path.read_bytes())
    profile = next((p for p in profiles['profiles'] if p['id'] == model_id), None)
    if profile is None: raise ValueError('Actual measured rider contact profile missing')
    validate_profile(profile)
    if profile['kind'] != 'motorcycle': raise ValueError('Bicycle pedaling requires actual visible pedal articulation; this fixture supports motorcycle fixed pegs only')
    catalog_bytes = catalog_path.read_bytes(); catalog = json.loads(catalog_bytes); model = catalog['models'].get(model_id)
    if model is None or model['id'] != model_id or not model['runtime_ready'] or model['vehicle_class'] != 'motorcycle': raise ValueError('Bike needs actual successful native import/catalog admission')
    prep_file = project_file(model['preparation_manifest']); prep = json.loads(prep_file.read_bytes())
    if prep_file != project_file(profile['manifest_file']) or sha(prep_file) != profile['manifest_sha256'] or model['preparation_sha256'] != sha(prep_file) or prep['parts']['Body']['sha256'] != profile['body']['sha256'] or sha(project_file(profile['body']['file'])) != profile['body']['sha256']:
        raise ValueError('Actual bike preparation/Body no longer matches contact measurements')
    import_file = project_file(model['import_report'])
    if sha(import_file) != model['import_sha256']: raise ValueError('Actual bike native import proof changed')
    imported = json.loads(import_file.read_bytes()); packages = package_snapshot(model, imported)
    body = Body(stature_m=stature); lean = profile['torso_lean_prior_deg']
    local = profile_rider_pose((0, 0, 0), (0, 0, 0, 1), profile, 0., body=body, torso_lean_deg=lean)
    contact_error = max(math.dist(local['joints_enu_m']['hand_' + side], profile['anchors'][side + '_grip']) for side in ('left', 'right'))
    contact_error = max(contact_error, *(math.dist(local['contacts_enu_m'][side + '_foot'], profile['anchors'][side + '_foot']) for side in ('left', 'right')))
    if contact_error > .015: raise ValueError('Actual fixed rider contacts exceed15 mm fit bound')
    road = RoadSupport(scene['road_surfaces']['asphalt']); dimensions = model['dimensions_m']; wheelbase = model.get('wheelbase_m', 0.)
    route = json.loads(Path(route_path).read_bytes()) if route_path else choose_route(scene, road, dimensions, wheelbase, duration, speed)
    start, end = np.asarray(route['start_enu_m'], dtype=float), np.asarray(route['end_enu_m'], dtype=float)
    if start.shape != (3,) or end.shape != (3,) or not np.isfinite([start, end]).all(): raise ValueError('Finite ENU fixture route required')
    delta = end - start
    if abs(np.linalg.norm(delta[:2]) - duration * speed) > 1e-7 or np.linalg.norm(delta[:2]) < .01: raise ValueError('Straight route must match explicit positive travel and duration')
    tangent = delta / np.linalg.norm(delta[:2]); frames = []; max_residual = 0.; max_speed = 0.; max_angular = 0.; previous = None
    feet = [dict(sole_enu_m=local['contacts_enu_m'][side + '_foot'], yaw_rad=0., stance=True) for side in ('left', 'right')]
    for frame in range(round(duration * sample_hz) + 1):
        t = frame / sample_hz; root = road.pose(start + delta * (t / duration), tangent, dimensions, wheelbase)
        max_residual = max(max_residual, root.pop('support_residual_m')); root.pop('support_triangle_indices')
        if previous is not None:
            max_speed = max(max_speed, math.dist(root['position_enu_m'], previous['position_enu_m']) * sample_hz)
            angle = 2 * math.acos(min(1., abs(float(np.dot(root['quaternion_xyzw'], previous['quaternion_xyzw'])))))
            max_angular = max(max_angular, angle * sample_hz)
        frames.append(dict(time_s=t, actors=[dict(joints=[local['joints_enu_m'][name] for name in JOINTS], yaw_rad=0., feet=feet, state='motorcycle_seated', vehicle_root=root)])); previous = root
    if max_speed > 8 or max_angular > .5: raise ValueError('Prepared sampled support roots exceed explicit low-speed/angular fixture envelope')
    output.mkdir(parents=True)
    catalog_copy = output / 'ground_catalog_snapshot.json'; catalog_copy.write_bytes(catalog_bytes)
    route_file = output / 'route_request.json'; route_file.write_bytes(canonical(route))
    target_id = 'rider_vehicle_0'; identity = 'motorcycle_rider_0'; vary = appearance(identity, seed); palette = vary.pop('palette')
    vary.update(stature_m=stature, uniform_mesh_scale=stature / 1.75, size_model='Caller-selected adult stature accepted by actual per-asset fixed-contact IK; not demographic statistics')
    attachment = dict(kind='ground_vehicle_visual', target_id=target_id, model_id=model_id, coordinates='vehicle_flu_m', motion='motorcycle_fixed_pegs',
        catalog_file=catalog_copy.relative_to(ROOT).as_posix(), catalog_sha256=sha(catalog_copy), body_file=profile['body']['file'], body_sha256=profile['body']['sha256'],
        prepared_manifest_file=model['preparation_manifest'], prepared_manifest_sha256=sha(prep_file), import_report_file=model['import_report'], import_report_sha256=sha(import_file),
        contact_profile_file=profiles_path.relative_to(ROOT).as_posix(), contact_profile_sha256=sha(profiles_path), contact_profile_id=model_id,
        stature_min_m=1.6, stature_max_m=2., contact_fit_max_error_m=contact_error, max_speed_mps=8., max_angular_speed_rad_s=.5,
        package_sha256=packages, anchors=profile['anchors'], torso_lean_deg=lean,
        scope='Static joined motorcycle visual driven by sampled road support, with fixed local rider contacts. No ordinary IDM target, tyre forces, balance dynamics, steering/wheel/peg animation or native mesh fit claim.')
    actor = dict(id=identity, seed=seed, stature_m=stature, body=asdict(body), palette=palette, appearance=vary, attachment=attachment,
                 behavior=dict(state='motorcycle_seated', speed_mps=speed, target_id=target_id))
    sources = ['tools/prepare_rider_clip.py', 'tools/rider_asset_profiles.py', 'tools/human_motion.py', 'tools/prepare_human_population_clip.py', 'tools/prepare_human_fixture.py',
               'Source/TruthTracks/GroundVehicleSupport.h', 'Source/TruthTracks/VehicleContact.h', 'Source/TruthTracks/TruthRoads.cpp']
    clip = dict(schema_version=1, format='truthtracks_human_clip_v1', attachment_version=1, duration_s=duration, sample_hz=sample_hz,
        actors=[actor], joint_names=JOINTS, frames=frames, asset_file=ASSET_PATH.relative_to(ROOT).as_posix(), asset_sha256=sha(ASSET_PATH),
        scene_file=scene_path.relative_to(ROOT).as_posix(), scene_sha256=sha(scene_path), route_file=route_file.relative_to(ROOT).as_posix(), route_sha256=sha(route_file),
        source_sha256={name: sha(ROOT / name) for name in sources}, support=dict(kind='vehicle_pegs', support_kind='sampled_asphalt_footprint_plane',
            coordinate_scope='Local FLU landmarks; native composes them from the exact submitted supported bike root at each shutter time.',
            asphalt_baked_height=True, asphalt_offset_m=.04, ground_reserve_m=.005, maximum_sampled_plane_residual_m=max_residual,
            maximum_sampled_root_speed_mps=max_speed, maximum_sampled_root_angular_speed_rad_s=max_angular, maximum_fixed_contact_error_m=contact_error,
            native_terrain=False, tyre_force_model=False),
        limits=['Isolated low-speed straight-road visual fixture; no ordinary traffic/crowd collision avoidance or two-wheel balance/tyre-force certification.',
                'Fixed seat/grip/peg contacts are approximate source-geometry choices; no manufacturer ergonomics or anatomical approval.',
                'Bike wheel/steering geometry is joined and static. Visible wheel spin, steering, suspension and bicycle pedaling remain separate.',
                'Native interpolation, supported-root agreement, Mike skeletal rider/shoe fit and actual rendered contacts remain acceptance gates.'])
    target = output / 'human_clip.json'; target.write_bytes(canonical(clip))
    report = dict(passed=True, clip=receipt(target), scene=receipt(scene_path), catalog=receipt(catalog_copy), profile=receipt(profiles_path),
        model_id=model_id, target_id=target_id, attachment=attachment, frames=len(frames), duration_s=duration, sample_hz=sample_hz, support=clip['support'],
        route=route, native_rendered=False, source_assets_written=False, existing_clip_inputs_mutated=False)
    (output / 'preparation_report.json').write_bytes((json.dumps(report, indent=2) + '\n').encode())
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profiles', type=Path, default=ROOT / 'Saved/AssetStaging/ground_vehicles_20261017/rider_anchors_v1/contact_profiles_v2.json')
    parser.add_argument('--catalog', type=Path, default=ROOT / 'data/assets/vehicles/ground_catalog.json'); parser.add_argument('--model', default='Ground_CRF450R2014')
    parser.add_argument('--route', type=Path); parser.add_argument('--duration', type=float, default=4.); parser.add_argument('--sample-hz', type=int, default=120)
    parser.add_argument('--speed', type=float, default=2.); parser.add_argument('--stature', type=float, default=1.75); parser.add_argument('--seed', type=int, default=42)
    a = parser.parse_args()
    print(json.dumps(prepare(a.scene, a.output, a.profiles, a.catalog, a.model, a.duration, a.sample_hz, a.speed, a.stature, a.seed, a.route), indent=2))
