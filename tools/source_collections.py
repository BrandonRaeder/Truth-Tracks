"""Explicit, disjoint aircraft members inside a single downloaded source file.

A collection is an inventory/selection contract, never a blanket license or
runtime approval. Every member retains its own recipe and acceptance evidence.
"""
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FILE=ROOT/'data/assets/source_model_collections.json'
TOKEN=re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}')


def validate(data):
    if not isinstance(data,dict) or data.get('schema_version')!=1 or not isinstance(data.get('collections'),list) or len(data['collections'])>64:raise ValueError('Invalid source collections')
    result={};ids=set();runtime_ids=set()
    for collection in data['collections']:
        if not isinstance(collection,dict) or not isinstance(collection.get('source'),dict):raise ValueError('Invalid source collection record')
        identifier=collection.get('id','');source=collection.get('source',{});sha=source.get('sha256','')
        if not TOKEN.fullmatch(identifier) or identifier in ids or not re.fullmatch('[0-9a-f]{64}',sha) or sha in result:raise ValueError('Duplicate/invalid source collection identity')
        members=collection.get('members');inventory=collection.get('source_objects')
        if not isinstance(members,list) or not 2<=len(members)<=64 or not isinstance(inventory,list) or not inventory or len(inventory)>256 or any(not isinstance(v,str) or not v for v in inventory) or len(set(inventory))!=len(inventory):raise ValueError('Invalid collection inventory')
        keys=set();objects=set()
        for member in members:
            if not isinstance(member,dict):raise ValueError('Invalid source member record')
            key=member.get('key','');rid=member.get('runtime_id','');selection=member.get('objects')
            if not TOKEN.fullmatch(key) or key in keys or not TOKEN.fullmatch(rid) or rid in runtime_ids:raise ValueError('Duplicate/invalid collection member identity')
            if not isinstance(selection,list) or not selection or any(not isinstance(v,str) or not v or len(v)>128 for v in selection) or len(set(selection))!=len(selection) or objects.intersection(selection):raise ValueError('Overlapping/invalid collection member objects')
            if member.get('decision') not in ('pending_review','eligible_for_preparation','held_for_review'):raise ValueError('Invalid member review decision')
            if member['decision']=='held_for_review' and len(member.get('reason','').strip())<20:raise ValueError('Held member needs a concrete reason')
            keys.add(key);runtime_ids.add(rid);objects.update(selection)
        if objects!=set(inventory):raise ValueError('Source collection must account for every inventoried mesh exactly once')
        ids.add(identifier);result[sha]=collection
    return result


def load(path=FILE):
    path=Path(path)
    if not path.exists():return {}
    if path.stat().st_size>1024*1024:raise ValueError('Source collection file exceeds bounds')
    return validate(json.loads(path.read_bytes()))


def require_member(recipe,collections=None):
    collections=load() if collections is None else collections
    source=recipe.get('original_source',recipe.get('source',{}));collection=collections.get(source.get('sha256'))
    declared=recipe.get('source_collection')
    if collection is None:
        if declared is not None:raise ValueError('Unknown source collection')
        return None
    if not isinstance(declared,dict) or declared.get('id')!=collection['id']:raise ValueError('Collection source requires explicit member binding')
    member=next((m for m in collection['members'] if m['key']==declared.get('member_key')),None)
    if member is None or recipe.get('id')!=member['runtime_id'] or member['decision']!='eligible_for_preparation':raise ValueError('Unknown,held or pending source member')
    chosen=[v for part in recipe.get('components',[]) for v in part.get('objects',[])]
    if len(chosen)!=len(set(chosen)) or set(chosen)!=set(member['objects']):raise ValueError('Recipe objects differ from reviewed source member')
    return member


def runtime_ids(value):
    if not isinstance(value,(str,list,tuple)):raise ValueError('Invalid registered model identities')
    result=[value] if isinstance(value,str) else list(value)
    if len(result)!=len(set(result)) or any(not isinstance(v,str) or not TOKEN.fullmatch(v) for v in result):raise ValueError('Invalid registered model identities')
    return sorted(result)


def require_runtime_admission(record):
    allowed=record.get('runtime_admission_allowed',True)
    if type(allowed) is not bool:raise ValueError('Runtime admission flag must be boolean')
    if not allowed:raise ValueError('Source review only: metric/identity acceptance is pending')
