"""Deterministic, constrained vegetation synthesis from categorical land cover.

Positions and heights are inferred; this is not a surveyed tree inventory.
UTM-anchored candidate cells keep shared areas stable across nearby scenes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from collections import Counter
from PIL import Image
from pyproj import Transformer
from shapely.geometry import Point, Polygon, LineString
from shapely.ops import unary_union
from shapely.prepared import prep
from prepare_scene import local_point
from ecology import ClimateSampler,CanopySampler,ForestTypeSampler,forest_conifer_fraction,profile,CODES
from wetlands import Sampler as WetlandSampler,warm_needleleaf_form
from open_conifer import Neighborhood,CoarseNeighborhood,form as open_conifer_form

ROOT=Path(__file__).resolve().parents[1]


def wetland_canopy_support(landcover,height,wet,climate_profile):
    # The coarse herbaceous-wetland class can contain a wooded stratum. Require
    # independent tall-canopy model support and a compatible historical forest
    # classification; height alone never turns grass, crops or lakes into trees.
    return landcover==90 and height is not None and math.isfinite(height) and height>=5 and warm_needleleaf_form(wet,climate_profile,tree_cover_supported=True)


def generate(scene,classes,seed=42,spacing=8):
    raster=scene['landcover_raster']
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude']
    zone=min(60,math.floor((lon+180)/6)+1);epsg=(32600 if lat>=0 else 32700)+zone
    to_utm=Transformer.from_crs(4326,epsg,always_xy=True);to_geo=Transformer.from_crs(epsg,4326,always_xy=True)
    center=to_utm.transform(lon,lat);radius=scene['radius_m']*1.3
    blocks=[Polygon([p[:2] for p in b['footprint']]).buffer(1.5) for b in scene['buildings']]
    blocks.extend(LineString([p[:2] for p in r['points']]).buffer(r.get('width_m',7.4)/2+2) for r in scene['roads'])
    blocks.extend(Polygon([p[:2] for p in p]) for p in scene.get('coast',{}).get('water_polygons',[]))
    blocks.extend(Polygon(r['exterior'],r['holes']) for b in scene.get('inland_water',{}).get('bodies',[]) for r in b.get('regions',[]))
    excluded=prep(unary_union(blocks))
    trees=[];climate=ClimateSampler(scene['ecology']) if scene.get('ecology') else None
    climate_counts=Counter();profile_counts=Counter();evidence_counts=Counter();polar_omitted=0
    canopy=CanopySampler(scene['canopy_evidence']) if scene.get('canopy_evidence') else None
    canopy_counts=Counter();forest=ForestTypeSampler(scene['forest_type']) if scene.get('forest_type') else None;forest_counts=Counter()
    wetlands=WetlandSampler(scene['wetland_evidence'],scene['origin']) if scene.get('wetland_evidence') else None
    wetland_counts=Counter();placement_counts=Counter()
    neighborhood=None;open_forms=0
    if forest:
        try:neighborhood=Neighborhood(classes,raster)
        except CoarseNeighborhood:pass # Keep broader functional forms on coarse legacy crops.
    for gx in range(math.floor((center[0]-radius)/spacing),math.ceil((center[0]+radius)/spacing)):
        for gy in range(math.floor((center[1]-radius)/spacing),math.ceil((center[1]+radius)/spacing)):
            cell=f'{epsg}:{gx}:{gy}:{seed}'
            rng=random.Random(int.from_bytes(hashlib.sha256(cell.encode()).digest()[:8],'big'))
            x=(gx+.5+rng.uniform(-.28,.28))*spacing;y=(gy+.5+rng.uniform(-.28,.28))*spacing
            longitude,latitude=to_geo.transform(x,y);east,north,_=local_point(latitude,longitude,lat,lon)
            u=(east-raster['west_m'])/(raster['east_m']-raster['west_m']);v=(raster['north_m']-north)/(raster['north_m']-raster['south_m'])
            if not (0<=u<1 and 0<=v<1):continue
            landcover=int(classes.getpixel((int(u*classes.width),int(v*classes.height))))
            if landcover not in (10,90):continue
            if excluded.covers(Point(east,north)):continue
            code,evidence=climate.at(longitude,latitude) if climate else (0,'legacy_unconditioned')
            model=profile(code,latitude)
            canopy_height=canopy.at(longitude,latitude) if canopy else None
            wet=wetlands.at(east,north) if wetlands else None
            if landcover!=10 and not wetland_canopy_support(landcover,canopy_height,wet,model['id']):continue
            if landcover!=10 and scene.get('terrain'):
                # New inferred stems outside the detailed display rectangle
                # belong to the context pipeline and its actual ground mesh.
                t=scene['terrain']
                if not t['west_m']<=east<=t['east_m'] or not t['south_m']<=north<=t['north_m']:continue
            climate_counts[CODES[code]]+=1;evidence_counts[evidence]+=1
            if canopy_height is not None:
                if canopy_height<3:canopy_counts['below_3m_omitted']+=1;continue
                canopy_counts['height_supported']+=1
                if not model['trees']:
                    # Finer evidence can contradict a coarse climate cell at
                    # treeline. Keep supported canopy; never cut it at that edge.
                    model={**profile(27,latitude),'id':'polar_canopy_supported'};canopy_counts['coarse_polar_override']+=1
            elif canopy:canopy_counts['unavailable_prior_fallback']+=1
            if not model['trees']:polar_omitted+=1;continue
            profile_counts[model['id']]+=1
            forest_code=forest.at(longitude,latitude) if forest else 255
            fraction=forest_conifer_fraction(forest_code,model['conifer_fraction'])
            if forest:forest_counts[str(forest_code)]+=1
            kind='conifer' if rng.random()<fraction else 'broadleaf'
            height=rng.uniform(*model[kind+'_height_m'])
            if canopy_height is not None:height=min(100,canopy_height)
            tree={'id':'tree_'+hashlib.sha256(cell.encode()).hexdigest()[:16],'position':[east,north,0],'kind':kind,'variant':rng.randrange(2) if kind=='conifer' else 0,'height_m':round(height,2),'yaw_deg':round(rng.uniform(0,360),2),'width_scale':round(rng.uniform(.8,1.15),3)}
            support='worldcover_tree_cover' if landcover==10 else 'forested_wetland_and_tall_predicted_canopy'
            placement_counts[support]+=1
            if landcover!=10:tree.update(placement_support=support,landcover_class=landcover,
                placement_inference='NWI forested needle-leaved class with CHMv2 predicted canopy >=5m despite coarse herbaceous-wetland cover; not a measured present stem/species')
            if climate:tree.update(climate_class=CODES[code],ecology_profile=model['id'],climate_evidence=evidence)
            if forest:tree['forest_type_code']=forest_code
            if canopy_height is not None:tree.update(height_source='CHMv2 predicted canopy height at candidate; capped at 100 m',source_canopy_height_m=canopy_height)
            if wet:
                tree.update(wetland_codes=wet['codes'],wetland_project_image_year_candidates=wet['project_image_year_candidates'])
                wetland_counts['mapped_candidates']+=1
                if warm_needleleaf_form(wet,model['id'],tree_cover_supported=True):
                    tree.update(kind='conifer',visual_form='warm_needleleaf_wetland',
                        leaf_type_evidence='NWI forested needle-leaved deciduous; combined with independently dated canopy/tree-cover evidence' if landcover==10 else 'Historical NWI forested needle-leaved deciduous plus independently modelled tall canopy; coarse WorldCover herbaceous wetland retained',
                        form_inference='Cypress-like warm-wetland visual prior, not measured species or present flooding')
                    wetland_counts['warm_needleleaf_form']+=1
                elif wet['definition'] is None:wetland_counts['conflicting_classifications_retained']+=1
            inferred=open_conifer_form(tree,neighborhood.at(u,v)) if neighborhood else None
            if inferred:tree.update(inferred);open_forms+=1
            trees.append(tree)
    result={'profile':'climate_conditioned_functional_v1' if climate else 'temperate_mixed_prototype','seed':seed,'candidate_spacing_m':spacing,'placement_source':'Inferred within ESA WorldCover tree cover, or herbaceous wetland with compatible historical NWI forest class and CHMv2 predicted canopy >=5m; mapped buildings, roads and lakes excluded','height_source':'inferred distribution; not lidar measurements','species_source':'broad functional types; regional species inventory and asset palettes remain incomplete','landcover_source':raster['source'],'instances':trees,'placement_support_counts':dict(placement_counts)}
    if climate:result.update(climate_source=scene['ecology'],climate_candidate_counts=dict(climate_counts),functional_profile_counts=dict(profile_counts),climate_evidence_counts=dict(evidence_counts),polar_tree_candidates_omitted=polar_omitted,
        inference='Heuristic functional-type/height priors, not measured species proportions. Polar climate excludes only synthesized WorldCover trees; explicit surveyed/planted tree support remains pending.',
        asset_limitations='Static fir and broadleaf proxies with height-fitted young conifers and a mature warm-temperate broadleaf; these do not establish local species, physical wind or rainforest structure.')
    if canopy:result.update(canopy_source=scene['canopy_evidence'],canopy_candidate_counts=dict(canopy_counts),height_source='CHMv2 model heights where valid, otherwise explicit climate prior; not lidar-measured individual trees')
    if forest:result.update(forest_type_source=scene['forest_type'],forest_type_counts=dict(forest_counts),species_source='CGLS 2019 forest leaf type where classified; climate prior for mixed/unknown/missing. Assets remain functional proxies, not measured species.',
        open_conifer_forms=open_forms,open_conifer_policy='Evergreen needleleaf evidence, 10..22 m height, complete ~60 m source-grid neighborhood with >=95% valid classes and <=65% tree-class area; functional open-crown prior, not measured species/crown closure')
    if wetlands:result.update(wetland_source=scene['wetland_evidence'],wetland_counts=dict(wetland_counts),
        wetland_policy='Palustrine needle-leaved deciduous forest plus warm climate selects a cypress-like form. Forest/emergent mosaics require independent tree-cover or predicted canopy >=5m in herbaceous-wetland cells; other splits remain ambiguous. Existing lattice/height evidence retained; new stems are inferred where these sources agree. Every candidate project year retained; no current inundation or measured species claim.')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--seed',type=int,default=42);parser.add_argument('--spacing',type=float,default=8);args=parser.parse_args()
    if not 5<=args.spacing<=30:parser.error('Candidate spacing must be 5–30 m')
    scene=json.loads(args.scene.read_text());raster=scene['landcover_raster']
    classes=Image.open(ROOT/raster['file'])
    scene['vegetation']=generate(scene,classes,args.seed,args.spacing)
    args.scene.write_text(json.dumps(scene,indent=2))
    print(json.dumps({'instances':len(scene['vegetation']['instances']),'profile':scene['vegetation']['profile']}))


if __name__=='__main__':main()
