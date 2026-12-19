"""Portable source/override signatures shared with the runtime basin validator."""
import hashlib
import math
import struct

def canonical_bytes(value):
    if value is None:return b'n'
    if isinstance(value,bool):return b't' if value else b'f'
    if isinstance(value,(int,float)):
        if not math.isfinite(value):raise ValueError('Nonfinite source geometry')
        return b'd'+struct.pack('<d',float(value))
    if isinstance(value,str):
        data=value.encode('utf-8');return b's'+struct.pack('<I',len(data))+data
    if isinstance(value,(list,tuple)):return b'a'+struct.pack('<I',len(value))+b''.join(canonical_bytes(v) for v in value)
    if isinstance(value,dict):return b'o'+struct.pack('<I',len(value))+b''.join(canonical_bytes(k)+canonical_bytes(value[k]) for k in sorted(value))
    raise ValueError('Unsupported source geometry value')

def geometry_digest(scene):
    geometry={'buildings':[b['footprint'] for b in scene.get('buildings',[])],
              'roads':[{'points':r['points'],'width_m':r['width_m']} for r in scene.get('roads',[])],
              'road_surfaces':{role:{k:v for k,v in scene['road_surfaces'][role].items() if k in ('vertices','triangles')}
                               for role in ('asphalt','sidewalk') if role in scene.get('road_surfaces',{})},
              'terrain_grading':scene.get('terrain_grading',{}).get('vertex_overrides',[])}
    return hashlib.sha256(canonical_bytes(geometry)).hexdigest()

def override_digest(overrides):
    return hashlib.sha256(struct.pack('<I',len(overrides))+b''.join(struct.pack('<Id',i,z) for i,z in overrides)).hexdigest()
