"""Prepare isolated human landmark replay on an existing scene's real surfaces.

No scene, native source, asset catalog or Unreal process is changed. Routes
are caller-supplied corridors, or generic candidates verified against prepared
sidewalk triangles. This is not a full navigation or crowd-avoidance solver.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from grade_roads import render_terrain
from rendered_terrain_height import RenderedHeight
from human_motion import Body, WalkPath, actor_variation, standing_pose, walking_pose
from prepare_human_fixture import ASSET_PATH

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ['ankle_left', 'ankle_right', 'elbow_left', 'elbow_right', 'hand_left', 'hand_right', 'head',
          'hip_left', 'hip_right', 'knee_left', 'knee_right', 'neck', 'pelvis', 'shoulder_left', 'shoulder_right']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value): return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


class SceneSupport:
    def __init__(self, scene, surface):
        self.surface = surface; self.terrain = render_terrain(scene); self.height_grid = RenderedHeight(self.terrain, native=True)
        t = self.terrain; self.bounds = (t['west_m'], t['south_m'], t['east_m'], t['north_m'])
        self.geometry = None
        # Source procedural mesh positions quantized after metre->centimetre
        # conversion, as a CPU float32 approximation. Native readback is next.
        mesh = scene.get('road_surfaces', {}).get('sidewalk', {})
        vertices = np.asarray(mesh.get('vertices', []), dtype=float)
        indices = np.asarray(mesh.get('triangles', []), dtype=int)
        if len(indices):
            self.triangles = (np.asarray(vertices * 100, dtype=np.float32).astype(float) / 100)[indices.reshape(-1, 3)]
            a = self.triangles[:, 1, :2] - self.triangles[:, 0, :2]; b = self.triangles[:, 2, :2] - self.triangles[:, 0, :2]
            self.triangles = self.triangles[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-10]
            self.polygons = shapely.polygons(self.triangles[:, :, :2]); self.tree = shapely.STRtree(self.polygons)
            self.geometry = shapely.union_all(self.polygons)
        if surface == 'sidewalk' and self.geometry is None: raise ValueError('Scene has no prepared sidewalk triangles')
        if surface not in {'sidewalk', 'terrain'}: raise ValueError('Unsupported walking surface')
        obstacles = [Polygon([p[:2] for p in b['footprint']]).buffer(.3) for b in scene.get('buildings', [])]
        obstacles.extend(Point(*tree['position'][:2]).buffer(.25) for tree in scene.get('vegetation', {}).get('instances', []))
        self.obstacles = shapely.union_all(obstacles)
        self.terrain_domain = shapely.box(*self.bounds)
        if surface == 'terrain':
            # Never silently walk terrain below rendered pavement or water.
            blocked = []
            for source in (scene.get('road_surfaces', {}).get('asphalt'), scene.get('road_surfaces', {}).get('sidewalk'), scene.get('water_surfaces')):
                if not isinstance(source, dict) or not source.get('triangles'): continue
                v = np.asarray(source['vertices']); f = np.asarray(source['triangles']).reshape(-1, 3)
                blocked.extend(shapely.polygons(v[f, :2]))
            if blocked: self.terrain_domain = self.terrain_domain.difference(shapely.union_all(blocked))

    def walkable(self, x, y, margin=.30):
        p = Point(x, y); footprint = p.buffer(margin)
        domain = self.geometry if self.surface == 'sidewalk' else self.terrain_domain
        return domain.covers(footprint) and not self.obstacles.intersects(footprint)

    def height(self, x, y):
        west, south, east, north = self.bounds
        if not west <= x <= east or not south <= y <= north: raise ValueError('Walking support leaves prepared core')
        if self.surface == 'terrain': return float(self.height_grid.height(np.array([[x, y]]))[0])
        hits = self.tree.query(Point(x, y), predicate='intersects')
        if not len(hits): raise ValueError('Foot leaves prepared sidewalk support')
        heights = []
        for i in hits:
            tri = self.triangles[i]; a, b = tri[1, :2] - tri[0, :2], tri[2, :2] - tri[0, :2]; d = np.array([x, y]) - tri[0, :2]
            den = a[0] * b[1] - a[1] * b[0]
            u = (d[0] * b[1] - d[1] * b[0]) / den; v = (a[0] * d[1] - a[1] * d[0]) / den
            heights.append(float(tri[0, 2] + u * (tri[1, 2] - tri[0, 2]) + v * (tri[2, 2] - tri[0, 2])))
        return max(heights)


def auto_route(scene, support, duration_s):
    needed = max(22., duration_s * 1.2 + 8)
    candidates = []
    for road in scene.get('roads', []):
        tags = road.get('tags', {})
        if tags.get('bridge', 'no') != 'no' or tags.get('tunnel', 'no') != 'no' or str(tags.get('layer', '0')) != '0': continue
        points = road['points']
        for a, b in zip(points, points[1:]):
            a = np.array(a[:2]); b = np.array(b[:2]); span = np.linalg.norm(b - a)
            if span < needed + 4: continue
            along = (b - a) / span; side = np.array([-along[1], along[0]])
            for sign in (-1, 1):
                for offset in (.6, .85, 1.1, 1.35):
                    displacement = side * sign * (road['width_m'] / 2 + offset)
                    for start in (2., max(2., (span - needed) / 2)):
                        p = a + along * start + displacement; q = p + along * needed
                        line = LineString([p, q])
                        if not support.geometry.covers(line.buffer(.32)) or support.obstacles.intersects(line.buffer(.32)): continue
                        probes = [line.interpolate(t, normalized=True) for t in np.linspace(0, 1, 65)]
                        z = [support.height(t.x, t.y) for t in probes]
                        slope = max(abs(b - a) for a, b in zip(z, z[1:])) / (needed / 64)
                        if slope > .18: continue
                        candidates.append((float(np.linalg.norm((p + q) / 2)), str(road['id']), p.tolist(), q.tolist(), slope))
    if not candidates: raise ValueError('No safe long sidewalk candidate; supply a corridor route explicitly')
    _, identity, p, q, slope = min(candidates)
    return {'schema_version': 1, 'surface': 'sidewalk', 'points_xy_m': [p, q], 'corner_radius_m': .6,
            'source': 'Generic source-road offset candidate, verified inside actual prepared sidewalk union; no location branches',
            'mapped_road_id': identity, 'maximum_sampled_slope': slope,
            'actors': [{'id': 'walker_0', 'state': 'walk', 'seed': 42, 'speed_mps': 1.1, 'start_distance_m': 2.},
                       {'id': 'standing_0', 'state': 'idle', 'seed': 43, 'distance_m': needed - 2, 'yaw_offset_rad': 1.2}]}


def prepare(scene_path, output, duration_s=12., sample_hz=120, route_path=None):
    scene_path, output = Path(scene_path).resolve(), Path(output).resolve()
    if output.exists(): raise ValueError('Output must be a new directory')
    if not 0 < duration_s <= 120 or sample_hz not in {30, 60, 120} or abs(duration_s * sample_hz - round(duration_s * sample_hz)) > 1e-8:
        raise ValueError('Invalid human clip duration/cadence')
    scene = json.loads(scene_path.read_text(encoding='utf-8-sig'))
    route = json.loads(Path(route_path).read_text()) if route_path else None
    support = SceneSupport(scene, route['surface'] if route else 'sidewalk')
    route = route or auto_route(scene, support, duration_s)
    path = WalkPath(route['points_xy_m'], route.get('corner_radius_m', .6), support.walkable)
    actors, bodies = [], []
    materials = json.loads(ASSET_PATH.read_text())['materials_linear_rgb']
    if route.get('schema_version') != 1 or not 1 <= len(route['actors']) <= 64: raise ValueError('Invalid human route/actors')
    ids = set()
    for actor in route['actors']:
        if actor['id'] in ids or actor['state'] not in {'walk', 'idle'}: raise ValueError('Duplicate actor ID/unsupported state')
        ids.add(actor['id']); prior = actor_variation(actor['id'], actor['seed'])
        # Body variation is explicit and bounded; pelvis/stride ratios remain
        # checked by the pose solver. Keep default stature for this first clip.
        body = Body(actor.get('stature_m', 1.75), actor.get('stride_m', 1.2)); bodies.append(body)
        header = {'id': actor['id'], 'seed': actor['seed'], 'stature_m': body.stature_m, 'body': asdict(body),
                  'palette': materials, 'behavior': actor, 'variation_priors': prior}
        if actor['state'] == 'walk':
            if not .5 <= actor['speed_mps'] <= 2 or actor['start_distance_m'] < body.stride_m or actor['start_distance_m'] + actor['speed_mps'] * duration_s > path.length_m - body.stride_m:
                raise ValueError('Walking trajectory needs route margins and bounded speed')
        elif not 0 <= actor['distance_m'] <= path.length_m: raise ValueError('Standing actor leaves route')
        actors.append(header)
    frames = []; max_contact_error = 0.
    for frame in range(round(duration_s * sample_hz) + 1):
        t = frame / sample_hz; poses = []
        for actor, body in zip(route['actors'], bodies):
            if actor['state'] == 'walk': pose = walking_pose(path, actor['start_distance_m'] + actor['speed_mps'] * t, support.height, body)
            else:
                xy = path.at(actor['distance_m']); f = path.forward(actor['distance_m'])
                pose = standing_pose(xy, math.atan2(f[1], f[0]) + actor.get('yaw_offset_rad', 0.), support.height, t, actor_variation(actor['id'], actor['seed'])['idle_phase'], body)
            feet = []
            for side in ('left', 'right'):
                foot = pose['feet'][side]; x, y, z = foot['sole_enu_m']
                if not support.walkable(x, y, .075): raise ValueError('Footprint leaves safe corridor')
                if foot['stance']: max_contact_error = max(max_contact_error, abs(z - support.height(x, y)))
                feet.append({k: foot[k] for k in ('sole_enu_m', 'yaw_rad', 'stance')})
            poses.append({'joints': [pose['joints_enu_m'][name] for name in JOINTS], 'yaw_rad': pose['yaw_rad'], 'feet': feet, 'state': pose['state']})
        frames.append({'time_s': t, 'actors': poses})
    output.mkdir(parents=True)
    route_file = output / 'route_request.json'; route_file.write_bytes(canonical(route))
    sources = ['tools/human_motion.py', 'tools/prepare_human_clip.py', 'tools/prepare_human_fixture.py', 'tools/rendered_terrain_height.py',
               'tools/landscape_height_encoding.py', 'tools/refine_terrain_surface.py', 'tools/grade_roads.py']
    clip = {'schema_version': 1, 'format': 'truthtracks_human_clip_v1', 'duration_s': duration_s, 'sample_hz': sample_hz,
            'actors': actors, 'joint_names': JOINTS, 'frames': frames,
            'asset_file': ASSET_PATH.relative_to(ROOT).as_posix(), 'asset_sha256': sha(ASSET_PATH),
            'scene_file': scene_path.relative_to(ROOT).as_posix(), 'scene_sha256': sha(scene_path),
            'route_file': route_file.relative_to(ROOT).as_posix(), 'route_sha256': sha(route_file),
            'source_sha256': {name: sha(ROOT / name) for name in sources},
            'support': {'kind': route['surface'], 'native_terrain': True, 'sidewalk': 'Barycentric actual prepared source triangles with CPU float32 centimetre quantization; no native readback yet',
                        'terrain': 'Existing RenderedHeight(native=True) LOD0 encoding/triangulation', 'maximum_stance_contact_error_m': max_contact_error},
            'limits': ['Original distance-view prototype; no native render/readback acceptance yet.',
                       'Native linear interpolation of 120/60/30Hz landmarks is an explicit approximation, not analytic shutter-time physiology.',
                       'Route checked against prepared pavement/terrain, building polygons and inferred tree trunk disks; other street furniture, moving traffic, animals and people are not an avoidance model.',
                       'No NavMesh/ZoneGraph/StateTree, crossing signals, crowd interaction, route discovery beyond candidate selection, acceleration/stop transition, or group formation in this first clip.',
                       'Terrain normals/shoe tilt, stairs and difficult terrain require later handling; unreachable steps refuse instead of stretching limbs.']}
    target = output / 'human_clip.json'; target.write_bytes(canonical(clip))
    result = {'passed': True, 'clip': target.relative_to(ROOT).as_posix(), 'sha256': sha(target), 'bytes': target.stat().st_size,
              'duration_s': duration_s, 'sample_hz': sample_hz, 'actors': len(actors), 'frames': len(frames),
              'route': route, 'support': clip['support'], 'scene_sha256': clip['scene_sha256'], 'native_rendered': False}
    (output / 'preparation_report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--scene', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--route', type=Path); p.add_argument('--duration', type=float, default=12.); p.add_argument('--sample-hz', type=int, default=120)
    a = p.parse_args(); print(json.dumps(prepare(a.scene, a.output, a.duration, a.sample_hz, a.route), indent=2))
