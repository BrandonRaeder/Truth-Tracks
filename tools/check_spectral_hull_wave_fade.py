"""Read-only geometric proof that a prepared hull stays in full wave fade.

The conservative swept-disc envelope includes every rotated source hull vertex
and the complete cubic-Hermite position interpolation between replay ticks.
This checks source mesh fade geometry, not measured GPU WPO or boat calibration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Polygon,LineString
from shapely.ops import unary_union
from fleet_replay import load

ROOT=Path(__file__).resolve().parents[1]


def check(scene_path,fleet_path):
    raw=scene_path.read_bytes();scene=json.loads(raw);spec=json.loads((fleet_path/'manifest.json').read_bytes())
    scene_sha=hashlib.sha256(raw).hexdigest();assert scene_sha==spec['scene_sha256']
    states,step=load(fleet_path/'fleet.bin',spec['binary_sha256'])
    surface=scene['water_surfaces'];vertices=np.asarray(surface['vertices']);faces=np.asarray(surface['triangles']).reshape(-1,3)
    fades=np.asarray(surface['shore_fade']);bad=(fades[faces]<1.).any(axis=1)
    polygons=shapely.polygons(vertices[faces[bad],:2]);tree=shapely.STRtree(polygons)
    coastal=scene.get('coastal_surface',{});regions=coastal.get('water_regions',scene['coast'].get('water_regions'))
    if regions is None:regions=[dict(exterior=p,holes=[]) for p in scene['coast']['water_polygons']]
    water=unary_union([Polygon(np.asarray(r['exterior'])[:,:2],[np.asarray(h)[:,:2] for h in r.get('holes',[])]) for r in regions])
    width=float(scene.get('surroundings',{}).get('native_water_overlap',{}).get('width_m',0.))
    edge=float(scene['radius_m'])*1.25-np.clip(width,0.,20.) if 'surroundings' in scene else 0.
    rows=[]
    for index,actor in enumerate(spec['actors']):
        if actor['class']!='ship':continue
        p=states[:,index,:2];v=states[:,index,3:5];delta=np.diff(p,axis=0)
        # H(u)-linear(u)=h10(u)(dt*v0-delta)+h11(u)(dt*v1-delta),
        # and |h10|,|h11| <=4/27 on the complete interval [0,1].
        error=(4./27)*(np.linalg.norm(step*v[:-1]-delta,axis=1)+np.linalg.norm(step*v[1:]-delta,axis=1))
        margin=float(error.max(initial=0.))
        hull_path=fleet_path/actor['spectral_response']['hull_file'];hull_raw=hull_path.read_bytes()
        assert hashlib.sha256(hull_raw).hexdigest()==actor['spectral_response']['hull_sha256']
        hull=json.loads(hull_raw);radius=float(np.linalg.norm(np.asarray(hull['vertices_m']),axis=1).max())
        # Use the larger declared navigation disc too, so the proof also covers
        # its collision/clearance envelope and is independent of orientation.
        radius=max(radius,float(actor['clearance_disc_radius_m']))
        corridor=LineString(p).buffer(radius+margin,quad_segs=64)
        # Polygonal circle chords under-approximate a disc; buffer a further
        # sagitta bound so the resulting envelope encloses the exact circle.
        sagitta=(radius+margin)*(1./np.cos(np.pi/256.)-1.)
        corridor=LineString(p).buffer(radius+margin+sagitta,quad_segs=64)
        intersections=tree.query(corridor,predicate='intersects')
        covered=bool(water.covers(corridor));runtime=covered and not len(intersections)
        native_margin=float(edge-20.-(np.abs(p).max()+radius+margin+sagitta)) if edge>0 else None
        nearest=float(shapely.distance(corridor,polygons[int(tree.nearest(corridor))])) if len(polygons) else None
        rows.append(dict(actor=actor['id'],model=actor['visual_model'],ticks=len(p),duration_s=(len(p)-1)*step,
                         source_hull_vertices=len(hull['vertices_m']),swept_disc_radius_m=radius,
                         hermite_interpolation_deviation_bound_m=margin,circle_polygon_sagitta_guard_m=sagitta,
                         route_east_north_min_m=p.min(axis=0).tolist(),route_east_north_max_m=p.max(axis=0).tolist(),
                         source_water_domain_covers_entire_swept_envelope=covered,
                         intersected_triangles_with_any_attenuated_vertex=len(intersections),
                         minimum_envelope_distance_to_attenuated_triangle_m=nearest,
                         runtime_fade_identically_one_for_entire_hull_and_all_interpolated_times=runtime,
                         native_edge_half_size_m=float(edge),native_full_fade_inset_m=20.,
                         native_full_wave_margin_m=native_margin,
                         native_fade_identically_one_for_entire_hull_and_all_interpolated_times=native_margin is None or native_margin>=0.,
                         passed=runtime and (native_margin is None or native_margin>=0.)))
    assert rows
    return dict(passed=all(row['passed'] for row in rows),scene=str(scene_path),scene_sha256=scene_sha,
                fleet=str(fleet_path),fleet_sha256=spec['binary_sha256'],runtime_source_fade_transition_m=8.,
                attenuated_source_triangles=int(bad.sum()),source_triangles=len(faces),actors=rows,
                scope='Read-only source geometry and preserved 120Hz fleet data. Conservative orientation-independent swept hull/navigation discs include complete Hermite position interpolation. All intersected runtime triangles have fade=1 at every vertex; affine interpolation and subsequent conforming subdivision retain 1. Native square edge fade is 1 throughout the envelope too. This does not measure GPU displacement interpolation error, missing wave geometry, diffraction or calibrated vessel response.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--scene',type=Path,default=ROOT/'data/scenes/online_alki.json')
    parser.add_argument('--fleet',type=Path,default=ROOT/'Saved/Diagnostics/spectral_pressure/workboat_moderate')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/spectral_hull_wave_fade.json');args=parser.parse_args()
    result=check(args.scene,args.fleet);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));assert result['passed']


if __name__=='__main__':main()
