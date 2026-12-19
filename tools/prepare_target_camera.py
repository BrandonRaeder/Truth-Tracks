"""MIT. Prepare a level, replay-derived trailing-quarter target camera.

Uses every native visual-part box (including conservative rotor envelopes),
then tests a continuous two-pose camera against actual replay samples. This is
geometric framing, not a rendered fog, cloud, lighting or occlusion acceptance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from camera_path import at as camera_at, validate_path
from fleet_replay import at as fleet_at, load
from refine_terrain_surface import terrain_heights
from validate_fleet_aircraft_clearance import model_boxes, SIGNS
from validate_spectral_pressure import tide_levels

ROOT = Path(__file__).resolve().parents[1]


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def select_target(actors, actor_id=None, actor_class='aircraft'):
    """Select identity from the manifest, never from model-name substrings."""
    matches = [i for i, actor in enumerate(actors)
               if actor.get('class') == actor_class and (actor_id is None or actor.get('id') == actor_id)]
    if not matches:
        raise ValueError('No requested target class/ID in this replay')
    if actor_id is not None and len(matches) != 1:
        raise ValueError('Target ID is not unique')
    return matches[0]


def look_pose(position, target):
    forward = np.asarray(target, float) - position
    length = np.linalg.norm(forward)
    if not math.isfinite(length) or length <= 1e-9:
        raise ValueError('Degenerate camera look vector')
    forward /= length
    left = np.cross([0., 0., 1.], forward)
    if np.linalg.norm(left) <= 1e-9:
        raise ValueError('Vertical-only look cannot define a level horizon')
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    return dict(position_enu_m=position.tolist(),
                orientation_xyzw_enu=Rotation.from_matrix(np.column_stack((forward, left, up))).as_quat().tolist())


def framing(path, geometry, times, duration, focal_mm, aspect):
    scale = np.array([18. / focal_mm, 18. / focal_mm / aspect])
    maximum = np.zeros(2)
    minimum_depth = math.inf
    span = []
    horizon_error = 0.
    eyes = []
    for time, points in zip(times, geometry, strict=True):
        eye, extrinsic = camera_at(path, float(time), duration)
        eyes.append(eye)
        horizon_error = max(horizon_error, abs(float(extrinsic[0, 2])))
        optical = points @ extrinsic[:, :3].T + extrinsic[:, 3]
        minimum_depth = min(minimum_depth, float(optical[:, 2].min()))
        if minimum_depth <= 0:
            return dict(maximum_absolute_ndc=math.inf)
        ndc = optical[:, :2] / optical[:, 2, None] / scale
        maximum = np.maximum(maximum, np.abs(ndc).max(axis=0))
        span.append(np.ptp(ndc, axis=0) * .5)
    span = np.asarray(span)
    return dict(maximum_absolute_ndc=float(maximum.max()),
                maximum_absolute_ndc_xy=maximum.tolist(),
                minimum_forward_depth_m=minimum_depth,
                minimum_image_span_fraction_xy=span.min(axis=0).tolist(),
                maximum_image_span_fraction_xy=span.max(axis=0).tolist(),
                maximum_horizon_roll_sine=horizon_error,
                eye_positions=np.asarray(eyes))


def make_camera(states, local_corners, times, duration, *, min_distance=100.,
                max_distance=250., elevation=40., focal_mm=28., aspect=16/9,
                max_ndc=.7):
    """Search bounded world-space quarter offsets; never follow body roll.

    Camera position interpolates between the endpoint target centres plus one
    constant ENU offset. Both endpoint orientations use the same world-up look
    direction. Actual intermediate motion is checked rather than assumed linear.
    """
    states = np.asarray(states, float)
    local_corners = np.asarray(local_corners, float)
    times = np.asarray(times, float)
    parameters = [min_distance, max_distance, elevation, focal_mm, aspect, max_ndc, duration]
    if (not np.isfinite(parameters).all() or not 0 < min_distance <= max_distance
            or elevation <= 0 or focal_mm <= 0 or aspect <= 0 or not 0 < max_ndc < 1
            or duration <= 0):
        raise ValueError('Invalid camera framing limits')
    if (states.shape != (len(times), 13) or len(times) < 2
            or local_corners.ndim != 2 or local_corners.shape[1] != 3 or len(local_corners) < 8
            or not np.isfinite(states).all() or not np.isfinite(local_corners).all()
            or not np.isfinite(times).all() or times[0] != 0 or times[-1] != duration
            or np.any(np.diff(times) <= 0)):
        raise ValueError('Invalid actual replay geometry/times')
    axes = Rotation.from_quat(states[:, 6:10]).as_matrix()
    geometry = np.einsum('nij,vj->nvi', axes, local_corners) + states[:, None, :3]
    centres = (geometry.min(axis=1) + geometry.max(axis=1)) * .5
    direction = centres[-1, :2] - centres[0, :2]
    if np.linalg.norm(direction) < 1.:
        direction = np.mean(states[:, 3:5], axis=0)
    if np.linalg.norm(direction) < .1:
        direction = axes[len(states)//2, :2, 0]
    if np.linalg.norm(direction) <= 1e-9:
        raise ValueError('No stable horizontal track or body-forward reference')
    forward = direction / np.linalg.norm(direction)
    left = np.array([-forward[1], forward[0]])
    candidates = []
    # A fixed world-space back-quarter view, with either side available. These
    # are view directions relative to actual track, not geographic coordinates.
    for angle in (45., 35., 55.):
        radians = math.radians(angle)
        for side in (-1, 1):
            horizontal = -math.cos(radians)*forward + side*math.sin(radians)*left
            for distance in np.linspace(min_distance, max_distance, 31):
                offset = np.r_[horizontal*distance, elevation]
                poses = [look_pose(centre+offset, centre) for centre in centres[[0, -1]]]
                path = dict(version=1, duration_s=duration, start=poses[0], end=poses[1])
                validate_path(path)
                metrics = framing(path, geometry, times, duration, focal_mm, aspect)
                if metrics['maximum_absolute_ndc'] > max_ndc:
                    continue
                eyes = metrics.pop('eye_positions')
                standoffs = np.linalg.norm(eyes[:, :2]-centres[:, :2], axis=1)
                if standoffs.min() < min_distance-1e-8 or standoffs.max() > max_distance+1e-8:
                    continue
                if metrics['maximum_horizon_roll_sine'] > 1e-10:
                    raise ValueError('Camera acquires horizon roll')
                metrics.update(samples=len(times), sample_times_s=times.tolist(), maximum_ndc_limit=max_ndc,
                               nominal_horizontal_standoff_m=float(distance),
                               actual_horizontal_standoff_range_m=[float(standoffs.min()), float(standoffs.max())],
                               target_centre_elevation_range_m=[float((eyes[:, 2]-centres[:, 2]).min()), float((eyes[:, 2]-centres[:, 2]).max())],
                               fixed_offset_enu_m=offset.tolist(), track_forward_enu_xy=forward.tolist(),
                               trailing_quarter_angle_deg=angle, side_relative_to_track=side,
                               orientation_policy='One fixed world-up look direction at both endpoints; no aircraft bank, pitch or roll tracking',
                               interpolation='World position linear and quaternion shortest-arc SLERP between exactly two poses',
                               limitation='Full conservative native visual boxes are inside the geometric frustum at the declared finite times. Continuous interpolation does not prove between-sample framing, rendered visibility, fog/cloud attenuation, depth occlusion or collision clearance.')
                candidates.append((float(distance), abs(angle-45.), side, path, metrics, eyes, geometry))
                break
    if not candidates:
        raise ValueError('No two-pose trailing-quarter camera satisfies the requested bounds/standoff/frustum limits')
    _, _, _, path, metrics, eyes, geometry = min(candidates, key=lambda row: row[:3])
    return path, metrics, eyes, geometry


def bound_json(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError('Input SHA differs: '+str(path))
    return json.loads(raw), raw


def prepare(folder, scene_path, *, actor_id=None, actor_class='aircraft',
            min_distance=100., max_distance=250., elevation=40., cloud_base_asl_m=None,
            query_ocean=False):
    folder = Path(folder).resolve()
    manifest_path = folder/'manifest.json'
    manifest_raw = manifest_path.read_bytes()
    spec = json.loads(manifest_raw)
    scene_path = Path(scene_path).resolve()
    scene, scene_raw = bound_json(scene_path, spec['scene_sha256'])
    binary = Path(spec['binary_file'])
    binary = binary if binary.is_absolute() else folder/binary
    values, step = load(binary, spec['binary_sha256'])
    catalog_path = folder/'fleet_visuals.json'
    if not catalog_path.is_file():
        catalog_path = ROOT/spec['visual_catalog_file']
    catalog, catalog_raw = bound_json(catalog_path, spec['visual_catalog_sha256'])
    environment_path = folder/spec['seakeeping_environment_file']
    environment, environment_raw = bound_json(environment_path, spec['seakeeping_environment_sha256'])
    if environment['scene_sha256'] != spec['scene_sha256'] or len(spec['actors']) != values.shape[1]:
        raise ValueError('Scene/environment/fleet membership differs')
    duration = float(spec['duration_s'])
    times = np.linspace(0., duration, 97)
    index = select_target(spec['actors'], actor_id, actor_class)
    actor = spec['actors'][index]
    model = catalog['models'][actor['visual_model']]
    boxes = model_boxes(model)
    local_corners = np.concatenate([centre+SIGNS*extent for centre, extent in boxes])
    states = np.asarray([fleet_at(values, step, index, float(t)) for t in times])
    path, metrics, eyes, geometry = make_camera(states, local_corners, times, duration,
        min_distance=min_distance, max_distance=max_distance, elevation=elevation)
    origin_altitude = float(scene['origin']['altitude_m'])
    water = tide_levels(environment, spec, times)
    terrain = scene['terrain']
    inside_extract = ((eyes[:, 0] >= terrain['west_m']) & (eyes[:, 0] <= terrain['east_m'])
                      & (eyes[:, 1] >= terrain['south_m']) & (eyes[:, 1] <= terrain['north_m']))
    terrain_under_eye = terrain_heights(terrain, eyes[:, :2])
    clearances = dict(samples=len(times), sample_times_s=times.tolist(),
        camera_altitude_asl_range_m=[float(eyes[:, 2].min()+origin_altitude), float(eyes[:, 2].max()+origin_altitude)],
        mean_water=dict(minimum_camera_height_above_mean_water_m=float((eyes[:, 2]-water).min()),
                        mean_water_local_range_m=[float(water.min()), float(water.max())],
                        minimum_target_bound_height_above_mean_water_m=float((geometry[:, :, 2].min(axis=1)-water).min()),
                        scope='Preserved static coastal mean level or preserved tide samples; separate from instantaneous waves'),
        terrain=dict(camera_samples_inside_extract=int(inside_extract.sum()), total_samples=len(times),
                     minimum_camera_height_above_source_terrain_m=float((eyes[:, 2]-terrain_under_eye).min()) if inside_extract.all() else None,
                     scope='Source DEM point samples under the camera only. Not a building, power-line or swept-path obstacle survey.'))
    water_polygons = scene.get('coast', {}).get('water_polygons', [])
    if water_polygons:
        import shapely
        polygons = shapely.union_all([shapely.Polygon(np.asarray(p)[:, :2]) for p in water_polygons])
        mapped = shapely.covers(polygons, shapely.points(eyes[:, :2]))
        clearances['mapped_water_camera_fraction'] = float(np.mean(mapped))
    else:
        mapped = np.zeros(len(times), bool)
        clearances['mapped_water_camera_fraction'] = None
    if cloud_base_asl_m is not None:
        if not math.isfinite(cloud_base_asl_m) or not 0 <= cloud_base_asl_m <= 20000:
            raise ValueError('Invalid scenario cloud base')
        clearances['cloud_base'] = dict(scenario_base_asl_m=cloud_base_asl_m,
            minimum_camera_distance_below_base_m=float(cloud_base_asl_m-origin_altitude-eyes[:, 2].max()),
            minimum_target_bound_distance_below_base_m=float(cloud_base_asl_m-origin_altitude-geometry[:, :, 2].max()),
            camera_below_base_at_all_samples=bool((origin_altitude+eyes[:, 2] < cloud_base_asl_m).all()),
            scope='Distance to a user-supplied scenario layer-base plane, not cloud-density sampling, cloud-top clearance or an atmospheric visibility guarantee')
    if query_ocean:
        forcing = spec.get('ocean_forcing', {})
        if (forcing.get('model') != 'truthtracks_deep_water_jonswap_fft_v2'
                or forcing.get('spatial_sampling') != 'fft_nodes_iL_over_N_bilinear_periodic'
                or not mapped.all() or environment.get('ocean_forcing') != forcing):
            raise ValueError('FFT camera query requires matched forcing and every camera point over mapped water')
        from ocean_surface import query
        fields, query_proof = query(times, eyes[:, None, :2],
            **{key: forcing[key] for key in ('grid', 'wind_u10_mps', 'fetch_m', 'wind_from_deg', 'seed')})
        clearance = eyes[:, 2]-water-fields[:, 0, 0]
        worst = int(np.argmin(clearance))
        clearances['represented_waves'] = dict(passed=bool((clearance > 0).all()),
            minimum_camera_point_clearance_m=float(clearance[worst]), worst_time_s=float(times[worst]),
            sampled_wave_displacement_range_m=[float(fields[:, 0, 0].min()), float(fields[:, 0, 0].max())],
            actual_query=query_proof,
            scope='One batched double-precision CPU four-cascade source FFT point query at each of97 times. Not a continuous swept-volume, GPU surface, spray-sheet or nonlinear breaking-water clearance guarantee.')
        if not (clearance > 0).all():
            raise ValueError('Camera intersects the represented source water at a sampled time')
    actor_ids = [a['id'] for a in spec['actors']]
    path.update(purpose='Close trailing-quarter view selected from actual actor class/ID, replay and conservative native visual bounds. All other fleet actors remain active.',
        fleet_binary_sha256=spec['binary_sha256'], fleet_manifest_sha256=sha(manifest_raw),
        actor_id=actor['id'], visual_model=actor['visual_model'], actor_ids=actor_ids,
        visual_models=[a['visual_model'] for a in spec['actors']], framed_actor_ids=[actor['id']],
        camera_model=dict(sensor_width_mm=36., focal_length_mm=28., output_aspect_ratio=16/9),
        framing_proof=metrics, clearance_proof=clearances)
    sources = ['tools/prepare_target_camera.py', 'tools/camera_path.py', 'tools/fleet_replay.py',
               'tools/validate_fleet_aircraft_clearance.py', 'tools/validate_spectral_pressure.py',
               'tools/refine_terrain_surface.py'] + (['tools/ocean_surface.py'] if query_ocean else [])
    report = dict(version=1, passed=True, scope='Offline finite-time target framing and separately reported camera clearances; no native render performed',
        fleet_manifest_sha256=sha(manifest_raw), fleet_binary_sha256=spec['binary_sha256'],
        visual_catalog_file=catalog_path.as_posix(), visual_catalog_sha256=sha(catalog_raw),
        scene_file=scene_path.as_posix(), scene_sha256=sha(scene_raw), environment_sha256=sha(environment_raw),
        target_actor_id=actor['id'], target_visual_model=actor['visual_model'], target_class=actor['class'],
        active_actor_count=len(actor_ids), active_actor_ids=actor_ids,
        active_class_counts={name: sum(a['class'] == name for a in spec['actors']) for name in sorted({a['class'] for a in spec['actors']})},
        duration_s=duration, native_visual_parts=len(boxes), native_visual_corner_count=len(local_corners),
        local_visual_bounds_flu_m=dict(minimum=local_corners.min(axis=0).tolist(), maximum=local_corners.max(axis=0).tolist()),
        framing=metrics, clearances=clearances,
        source_sha256={name: sha((ROOT/name).read_bytes()) for name in sources},
        limitations=['Geometric containment is sampled at97 times and does not establish actual visibility through rain, fog, cloud, other actors or scene geometry.',
                     'Camera motion is a continuous two-pose world path; the target replay, fleet membership and trajectories are unchanged.',
                     'Mean-water, layer-base and represented source-wave clearances are distinct checks, not physical camera collision or calibrated atmospheric visibility proofs.'])
    # A concurrent capture may read these immutable inputs, but never accept a
    # camera assembled across changed source data or a changed replay/catalog.
    for input_path, expected in ((manifest_path, sha(manifest_raw)), (binary, spec['binary_sha256']),
                                 (scene_path, spec['scene_sha256']), (catalog_path, spec['visual_catalog_sha256']),
                                 (environment_path, spec['seakeeping_environment_sha256'])):
        if sha(input_path.read_bytes()) != expected:
            raise ValueError('Camera input changed during preparation: '+str(input_path))
    return path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--actor-id')
    parser.add_argument('--actor-class', default='aircraft')
    parser.add_argument('--min-distance', type=float, default=100.)
    parser.add_argument('--max-distance', type=float, default=250.)
    parser.add_argument('--elevation', type=float, default=40.)
    parser.add_argument('--cloud-base-asl-m', type=float)
    parser.add_argument('--query-ocean', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    output = args.output or args.directory/'camera_target_close.json'
    if output.exists() or args.report.exists() or output.resolve() == args.report.resolve():
        raise ValueError('Will not overwrite a camera/report or combine them in one file')
    path, report = prepare(args.directory, args.scene, actor_id=args.actor_id, actor_class=args.actor_class,
        min_distance=args.min_distance, max_distance=args.max_distance, elevation=args.elevation,
        cloud_base_asl_m=args.cloud_base_asl_m, query_ocean=args.query_ocean)
    payload = (json.dumps(path, indent=2, allow_nan=False)+'\n').encode()
    report.update(camera_file=output.resolve().as_posix(), camera_sha256=sha(payload))
    output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('passed', 'camera_file', 'camera_sha256',
        'target_actor_id', 'target_visual_model', 'active_class_counts', 'framing', 'clearances')}, indent=2))


if __name__ == '__main__':
    main()
