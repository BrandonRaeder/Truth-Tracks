"""Attach location-sensitive driving assumptions without inventing legal limits.

Explicit OSM limits take precedence. Missing limits use documented simulation
priors based on road class and nearby building density; these are not surveyed
or jurisdiction-specific statutory speed limits.
"""
import argparse
import json
import math
from pathlib import Path
import re
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree


def tagged_speed(value):
    candidates=[]
    for part in str(value or '').split(';'):
        match=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kph|knots)?\s*',part)
        if match:
            speed=float(match[1])*({'mph':.44704,'knots':.514444}.get(match[2],1/3.6))
            if 0<speed<=70:candidates.append(speed)
    return min(candidates) if candidates else None


def policy(tags,built_up,reverse=False):
    # Reverse here is relative to the stored polyline, which prepare_scene
    # already reverses for OSM oneway=-1.
    osm_reverse=reverse ^ (tags.get('oneway')=='-1')
    key='maxspeed:backward' if osm_reverse else 'maxspeed:forward'
    explicit=tagged_speed(tags.get(key))
    if explicit is None:key='maxspeed';explicit=tagged_speed(tags.get(key))
    kind=tags.get('highway','unclassified')
    rural={'motorway':27.78,'trunk':22.22,'primary':19.44,'secondary':16.67,'tertiary':13.89,'unclassified':11.11,'residential':11.11,'service':5.56,'living_street':2.78}
    urban=dict(rural,trunk=16.67,primary=13.89,secondary=11.11,tertiary=11.11,unclassified=8.33,residential=8.33)
    desired=explicit if explicit is not None else (urban if built_up else rural).get(kind,8.33)
    factors=[]
    if tags.get('surface') in {'gravel','fine_gravel','dirt','earth','ground','sand','unpaved'}:
        desired=min(desired,8.33);factors.append('unpaved_surface')
    if tags.get('smoothness') in {'bad','very_bad','horrible','very_horrible','impassable'}:
        desired=min(desired,4.17);factors.append('rough_surface')
    if tags.get('junction')=='roundabout':desired=min(desired,8.33);factors.append('roundabout')
    if tags.get('highway')=='living_street':desired=min(desired,2.78);factors.append('shared_street')
    return {'desired_speed_mps':round(desired,6),'mapped_limit_mps':explicit,'limit_source':'osm:'+key if explicit is not None else 'unverified; no numeric OSM limit','fallback_context':'built_up' if built_up else 'sparse','road_class':kind,'reductions':factors}


def prepare(scene):
    centers=[Polygon([p[:2] for p in b['footprint']]).centroid for b in scene['buildings']]
    tree=STRtree(centers)
    mapped=0
    for road in scene['roads']:
        line=LineString([p[:2] for p in road['points']]);near=line.interpolate(.5,normalized=True)
        # Density is inferred from the requested scene, never its preset name.
        count=len(tree.query(near.buffer(100),predicate='intersects'))
        built=count>=12
        forward,backward=policy(road.get('tags',{}),built),policy(road.get('tags',{}),built,True)
        road['traffic']={'forward':forward,'backward':backward,'nearby_buildings_100m':count}
        road['speed_mps']=forward['desired_speed_mps']
        tags=road.get('tags',{})
        road['oneway']=tags.get('oneway') in {'yes','1','true','-1'} or (tags.get('oneway') not in {'no','0','false'} and (tags.get('junction')=='roundabout' or tags.get('highway')=='motorway'))
        mapped+=forward['mapped_limit_mps'] is not None
    scene['traffic_policy']={'version':1,'source':'OSM road tags plus local building-density inference','numeric_mapped_limits':mapped,'road_count':len(scene['roads']),'missing_limit_policy':'Conservative simulation priors; not legal limits. Urban context inferred from >=12 building centroids within 100 m of road midpoint.','runtime':'curvature planning, bounded acceleration and IDM following; connected junction control pending'}
    return scene


def main():
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);args=p.parse_args()
    scene=prepare(json.loads(args.scene.read_text()));args.scene.write_text(json.dumps(scene,indent=2))
    print(json.dumps(scene['traffic_policy']))

if __name__=='__main__':main()
