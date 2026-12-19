"""Resolve a bounded curated fleet registry before physical trajectory generation."""
import copy,hashlib,json,math,re
from pathlib import Path
from flight_profiles import load as load_profile
from fleet_articulations import validate_parts
from flight_geometry import validate_binding as validate_flight_geometry
ROOT=Path(__file__).resolve().parents[1]
CATALOG=ROOT/'data/assets/vehicles/fleet_catalog.json'
CATALOG_BYTE_LIMIT=4*1024**2

def load_catalog():
    data=CATALOG.read_bytes()
    if len(data)>CATALOG_BYTE_LIMIT:raise ValueError('Fleet catalog exceeds bounds')
    result=json.loads(data);models=result.get('models')
    if result.get('schema_version')!=1 or not isinstance(models,dict) or not 1<=len(models)<=512:raise ValueError('Invalid fleet catalog')
    return result,hashlib.sha256(data).hexdigest()

def resolve(catalog,model_id,role):
    if not isinstance(model_id,str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,63}',model_id):raise ValueError('Invalid fleet model ID')
    row=catalog['models'].get(model_id)
    if not row or row.get('fleet_role')!=role or not row.get('geometry_ready') or not row.get('playback_ready'):raise ValueError('Fleet model unavailable for '+role)
    kind='aircraft' if role=='aircraft' else 'ship'
    if row.get('class_name')!=kind or not row.get('rights',{}).get('unreal_compatibility'):raise ValueError('Fleet model class or rights provenance missing')
    profile=load_profile(row.get('trajectory_profile')) if kind=='aircraft' else None
    small=profile is not None and profile['integration']=='multirotor_powered_v1'
    for field,low,high in [('length_m',.1 if small else 2,300 if kind=='aircraft' else 450),('beam_m',.1 if small else 1,128),('height_m',.1,120)]:
        value=row.get(field)
        if type(value) not in [int,float] or not math.isfinite(value) or not low<=value<=high:raise ValueError('Invalid model '+field)
    parts=row.get('parts',{})
    validate_parts(parts, kind=='aircraft')
    for name,part in parts.items():
        path=part.get('path','');position=part.get('position_flu_m')
        if not path.startswith('/Game/Vehicles/') or len(path)>256:raise ValueError('Invalid fleet mesh path')
        if not isinstance(position,list) or len(position)!=3 or any(type(v) not in [int,float] or not math.isfinite(v) or abs(v)>300 for v in position):raise ValueError('Invalid fleet part position')
        if name=='Body' and position!=[0,0,0]:raise ValueError('Body mesh must use the declared reference origin')
    if kind=='aircraft':
        validate_flight_geometry(profile,row)
        if small:
            if {m['part_name'] for m in profile['motors']}!=set(parts)-{'Body'}:raise ValueError('Motor/visual part layout mismatch')
            for motor in profile['motors']:
                part=parts[motor['part_name']]
                if part['position_flu_m']!=motor['position_flu_m'] or part.get('axis_flu')!=[0,0,1] or part['spin_rpm']*motor['spin']<=0:raise ValueError('Motor/visual arm or spin mismatch')
    else:
        draft=row.get('draft_m')
        if type(draft) not in [int,float] or not math.isfinite(draft) or not 0<draft<=20:raise ValueError('Invalid ship draft')
    return copy.deepcopy(row),profile


def ship_fleet_selection(catalog,selection):
    """Resolve an explicit bounded list; duplicates mean multiple such vessels."""
    if not isinstance(selection,list) or not 1<=len(selection)<=32:
        raise ValueError('ship_fleet must contain1-32 model IDs')
    result=[]
    for index,model_id in enumerate(selection):
        if not isinstance(model_id,str):raise ValueError('ship_fleet entries must be model IDs')
        row=catalog['models'].get(model_id,{})
        role=row.get('fleet_role')
        if role not in ('boat','large_ship'):raise ValueError('ship_fleet contains an unavailable non-ship model')
        visual,_=resolve(catalog,model_id,role)
        result.append(dict(model_id=model_id,role=role,request_index=index,visual=visual))
    return result


def validate_ship_membership(spec,models):
    """Validate schema3 per-actor model/role/count membership from saved records.

    This uses the preserved visual registry, never a current mutable library.
    Schema2 callers retain their homogeneous requested_models validation.
    """
    if spec.get('schema_version')!=3:return None
    entries=spec.get('ship_fleet');actors=spec.get('actors')
    if not isinstance(entries,list) or not 1<=len(entries)<=32 or not isinstance(actors,list) or not 1<=len(actors)<=32:
        raise ValueError('Invalid heterogeneous ship fleet list')
    by_id={};roles={'boat':0,'large_ship':0,'aircraft':0}
    for actor in actors:
        if not isinstance(actor,dict) or not isinstance(actor.get('id'),str) or actor['id'] in by_id:
            raise ValueError('Duplicate or invalid fleet actor identity')
        by_id[actor['id']]=actor
    selected={}
    for index,item in enumerate(entries):
        if not isinstance(item,dict) or set(item)!={'actor_id','model_id','role','request_index'} or type(item.get('request_index')) is not int or item['request_index']!=index:
            raise ValueError('Invalid ship fleet request order')
        if any(not isinstance(item.get(key),str) for key in ('actor_id','model_id','role')):
            raise ValueError('Invalid ship fleet membership identifiers')
        actor=by_id.get(item['actor_id']);model=models.get(item['model_id'])
        if item['actor_id'] in selected or not actor or not model or item['role'] not in ('boat','large_ship'):
            raise ValueError('Invalid ship fleet actor/model membership')
        if (actor.get('class')!='ship' or actor.get('visual_model')!=item['model_id'] or actor.get('fleet_role')!=item['role'] or
            model.get('fleet_role')!=item['role'] or model.get('class_name')!='ship'):
            raise ValueError('Ship fleet model or role substitution')
        selected[item['actor_id']]=item;roles[item['role']]+=1
    for actor in actors:
        if actor.get('class')=='ship':
            if actor['id'] not in selected:raise ValueError('Ship actor missing from heterogeneous selection')
        elif actor.get('class')=='aircraft' and actor.get('fleet_role')=='aircraft':roles['aircraft']+=1
        else:raise ValueError('Unknown heterogeneous fleet actor role')
    for role,key in [('boat','ships'),('large_ship','large_ships'),('aircraft','aircraft')]:
        count=spec.get(key)
        if type(count) is not int or not 0<=count<=32 or count!=roles[role]:raise ValueError('Ship fleet count sum mismatch')
    if sum(roles.values())!=len(actors):raise ValueError('Ship fleet total count mismatch')
    return selected
