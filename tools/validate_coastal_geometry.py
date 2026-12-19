"""MIT. Bounded actual-mesh ocean approximation checks, independent CPU model.

Reads submitted float32 vertices/indices/half-exact UV1, not refiner intentions.
Compares finite moving ship-footprint samples with the immutable full FFT field.
This does not measure GPU vertex execution or certify a continuous/global max.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import numpy as np
import shapely
from scipy.spatial.transform import Rotation
from fleet_replay import load as load_fleet,at as fleet_at
from ocean_geometry_lod import height_mips,sample_height
from ocean_surface import provenance as ocean_provenance
from validate_ocean_reference import read as read_spectrum
from validate_spectral_pressure import tide_levels

ROOT=Path(__file__).resolve().parents[1]
VERTEX=np.dtype([('xyz','<f4',(3,)),('edge','<f4'),('valid','<f4'),('rgba','u1',(4,))])


def bound(folder,relative,expected,limit):
    root=Path(folder).resolve();path=(root/relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or not 0<path.stat().st_size<=limit:raise ValueError('Unsafe/missing/oversized coastal validation input: '+str(relative))
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Coastal validation input checksum: '+str(relative))
    return data


def parse_geometry(payload,proof):
    if len(payload)<16 or len(payload)>100*1024**2:raise ValueError('Coastal geometry byte bound')
    magic,version,count=struct.unpack_from('<8sII',payload)
    if magic!=b'TTCGEO1\0' or version!=1 or not 1<=count<=65536 or count!=len(proof['sections']):raise ValueError('Coastal geometry header')
    offset=16;sections=[];identities=set()
    for item in proof['sections']:
        start=offset
        if offset+148>len(payload):raise ValueError('Truncated coastal section header')
        kind,component,index,nv,ni=struct.unpack_from('<5I',payload,offset);offset+=20
        matrix=np.frombuffer(payload,'<f8',16,offset).reshape(4,4).copy();offset+=128
        if kind>1 or not 3<=nv<=4000000 or not 3<=ni<=24000000 or ni%3 or (kind,component,index) in identities:raise ValueError('Coastal geometry section bounds/identity')
        identities.add((kind,component,index));end=offset+nv*24+ni*4
        if end>len(payload):raise ValueError('Truncated coastal vertex/index data')
        vertices=np.frombuffer(payload,VERTEX,nv,offset).copy();vertex_offset=offset;offset+=nv*24
        faces=np.frombuffer(payload,'<u4',ni,offset).reshape(-1,3).copy();index_offset=offset;offset+=ni*4
        if faces.max()>=nv or not np.isfinite(matrix).all() or not np.isfinite(vertices['xyz']).all() or not np.isfinite(vertices['edge']).all():raise ValueError('Nonfinite coastal geometry or invalid index')
        if (not np.allclose(matrix[:3,:3]@matrix[:3,:3].T,np.eye(3),rtol=0,atol=1e-9) or
            not np.array_equal(matrix[:3,3],np.zeros(3)) or matrix[3,3]!=1):raise ValueError('Coastal transform is not a unit-scale affine transform')
        xyz=vertices['xyz'].astype(float);spacing=np.zeros(nv)
        for a,b in ((0,1),(1,2),(2,0)):
            distance=np.linalg.norm(xyz[faces[:,a]]-xyz[faces[:,b]],axis=1)/100
            np.maximum.at(spacing,faces[:,a],distance);np.maximum.at(spacing,faces[:,b],distance)
        edge=vertices['edge'].astype(float)
        # Float32 coordinate differences are exactly representable in double;
        # squared norm/sum/sqrt/divide have <=gamma(6) relative roundoff. C++
        # and NumPy can straddle an exact half boundary by one arithmetic ulp.
        arithmetic_bound=spacing*(6*np.finfo(float).eps)/(1-6*np.finfo(float).eps)
        if (edge<spacing-arithmetic_bound).any() or (edge>65504).any() or (vertices['valid']!=1).any() or not np.array_equal(edge.astype(np.float16).astype(float),edge):raise ValueError('Coastal UV1 is not a valid conservative exact-half incident edge')
        # Verify the exact upward-half encoding rather than accepting an
        # arbitrarily overconservative edge that would erase resolved waves.
        encodings=[]
        for possible in (np.maximum(0,spacing-arithmetic_bound),spacing+arithmetic_bound):
            encoded=possible.astype(np.float16);low=encoded.astype(float)<possible
            encoded[low]=np.nextafter(encoded[low],np.float16(np.inf),dtype=np.float16);encodings.append(encoded.astype(float))
        if not ((edge==encodings[0])|(edge==encodings[1])).all():raise ValueError('Coastal UV1 does not equal the half-ceiling of actual incident edges')
        world=np.column_stack((xyz,np.ones(nv)))@matrix;enu=world[:,:3]*[.01,-.01,.01]
        expected_kind='core_runtime' if kind==0 else 'context_runtime'
        primitive_extent=float(item['primitive_max_wpo_extent_cm'])/100;material_extent=float(item['material_max_wpo_displacement_cm'])/100;bounds=np.asarray(item['bounds_extent_cm'],float)/100
        if not math.isfinite(primitive_extent) or primitive_extent<0 or not math.isfinite(material_extent) or material_extent<0 or bounds.shape!=(3,) or not np.isfinite(bounds).all() or (bounds<0).any():raise ValueError('Coastal primitive/material WPO or culling bounds')
        if (item['kind']!=expected_kind or item['component_index']!=component or item['section_index']!=index or
            item['vertices']!=nv or item['indices']!=ni or item['header_offset']!=start or item['vertex_offset']!=vertex_offset or item['index_offset']!=index_offset or
            not np.array_equal(np.asarray(item['component_to_world_cm_row_major']).reshape(4,4),matrix) or item['spacing_readback_valid'] is not True):raise ValueError('Coastal JSON/binary section contract mismatch')
        sections.append(dict(kind=expected_kind,vertices=enu,faces=faces,edges=edge,fade=vertices['rgba'][:,0].astype(float)/255,
            actual_edges=spacing,spacing_arithmetic_bound_m=float(arithmetic_bound.max()),component=component,section=index))
        sections[-1].update(primitive_wpo_extent_m=primitive_extent,material_wpo_extent_m=material_extent,bounds_extent_m=bounds)
    if offset!=len(payload) or proof['bytes']!=len(payload) or proof['vertex_stride_bytes']!=24:raise ValueError('Coastal geometry trailing data/layout')
    return sections


def locate(points,sections):
    """Actual submitted triangles, never a newly inferred triangulation."""
    vertices=[];faces=[];kinds=[];edges=[];fades=[];extents=[];offset=0
    for section in sorted(sections,key=lambda s:s['kind']!='core_runtime'):
        vertices.append(section['vertices']);faces.append(section['faces'].astype(np.int64)+offset);offset+=len(section['vertices'])
        kinds.append(np.full(len(section['faces']),int(section['kind']!='core_runtime'),np.uint8));edges.append(section['edges']);fades.append(section['fade'])
        extents.append(np.full(len(section['faces']),section['primitive_wpo_extent_m']))
    vertices=np.concatenate(vertices);faces=np.concatenate(faces);edges=np.concatenate(edges);fades=np.concatenate(fades);kinds=np.concatenate(kinds)
    if len(faces)>8000000:raise ValueError('Coastal triangle lookup budget exceeds8million')
    # Index the much smaller point set, then stream8192 actual triangles. The
    # final hero mesh can contain4million triangles; building millions of GEOS
    # polygon objects simultaneously would need unnecessary gigabytes of RAM.
    tree=shapely.STRtree(shapely.points(points));selected=np.full(len(points),len(faces),dtype=np.int64);counts=np.zeros(len(points),dtype=np.int64)
    for start in range(0,len(faces),8192):
        triangles=vertices[faces[start:start+8192],:2];pairs=tree.query(shapely.polygons(triangles),predicate='intersects')
        if pairs.shape[1]:np.minimum.at(selected,pairs[1],pairs[0]+start);np.add.at(counts,pairs[1],1)
        if counts.sum()>2000000:raise ValueError('Coastal point/triangle intersection budget exceeds2million')
    found=selected<len(faces)
    if not found.all():raise ValueError(f'Ship footprint has {int((~found).sum())} uncovered actual-mesh sample points')
    triangle=vertices[faces[selected],:2];p=points-triangle[:,0]
    a=triangle[:,1]-triangle[:,0];b=triangle[:,2]-triangle[:,0];det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    if (abs(det)<1e-14).any():raise ValueError('Degenerate selected coastal triangle')
    u=(p[:,0]*b[:,1]-p[:,1]*b[:,0])/det;v=(a[:,0]*p[:,1]-a[:,1]*p[:,0])/det
    weights=np.column_stack((1-u-v,u,v))
    if weights.min()< -1e-9:raise ValueError('Coastal triangle barycentric lookup failed')
    active=np.unique(faces[selected]);remap=np.full(len(vertices),-1,dtype=np.int64);remap[active]=np.arange(len(active))
    if len(active)>200000:raise ValueError('Coastal active vertex field budget exceeds200000')
    return dict(vertices=vertices[active],edges=edges[active],fade=fades[active],triangles=remap[faces[selected]],weights=weights,
        sections=np.where(kinds[selected]==0,'core_runtime','context_runtime'),primitive_wpo_extent_m=np.concatenate(extents)[selected],active_vertex_count=len(active),covered_points=len(points),
        points_with_multiple_intersecting_triangles=int(np.sum(counts>1)),
        scope='Core-runtime then lowest submitted triangle index on overlaps; shared-edge duplicate triangles retained in coverage count')


def evolve(reference,time):
    n=reference['grid'];opposite=(-np.arange(n))%n;result=[]
    for row in reference['rows']:
        modes=row['modes'];h0=modes[:,:,0]+1j*modes[:,:,1];phase=np.exp(-1j*modes[:,:,4]*time)
        coefficients=h0*phase+np.conj(h0[opposite[:,None],opposite])*np.conj(phase)
        result.append((np.fft.ifft2(coefficients)*n*n).real)
    return result


def footprints(states,step,actors,times):
    points=[];labels=[];time_indices=[]
    for ti,time in enumerate(times):
        for ai,actor in enumerate(actors):
            if actor['class']!='ship':continue
            length,beam=actor.get('hydrodynamic_dimensions_m',[actor['length_m'],actor['beam_m'],actor['draft_m']])[:2]
            local=np.asarray([[x,y,0]for x in np.linspace(-.45*length,.45*length,5)for y in np.linspace(-.45*beam,.45*beam,3)])
            pose=fleet_at(states,step,ai,float(time));xy=(Rotation.from_quat(pose[6:10]).apply(local)+pose[:3])[:,:2]
            points.extend(xy);labels.extend([actor['id']]*len(xy));time_indices.extend([ti]*len(xy))
    if not points or len(points)>200000:raise ValueError('Ship footprint sample budget outside1..200000')
    return np.asarray(points),np.asarray(labels),np.asarray(time_indices)


def metrics(values):
    values=np.asarray(values);absolute=abs(values)
    return dict(samples=len(values),maximum_absolute_m=float(absolute.max()),rms_m=float(np.sqrt(np.mean(values**2))),
        percentile95_absolute_m=float(np.percentile(absolute,95)),mean_signed_m=float(values.mean()))


def texture_mips(field):
    """Ideal box averaging with float32 storage rounded at EVERY mip level."""
    result=[np.asarray(field,np.float32).astype(float)]
    while len(result[-1])>1:
        p=result[-1];result.append(((p[::2,::2]+p[1::2,::2]+p[::2,1::2]+p[1::2,1::2])*.25).astype(np.float32).astype(float))
    return result


def vertex_displacement(values,triangles,weights,fade,primitive_extent_m):
    """UE clamps EACH vertex's WPO, before triangle interpolation;0 is off."""
    original=values[triangles]*fade[triangles];limits=np.asarray(primitive_extent_m)[:,None]
    clamped=np.where(limits>0,np.clip(original,-limits,limits),original)
    result=np.sum(clamped*weights,axis=1);change=np.sum((clamped-original)*weights,axis=1)
    return result,change,float(abs(original).max())


def validate(folder,time_count=97,max_error_m=None):
    folder=Path(folder).resolve();manifest_path=folder/'manifest.json'
    if manifest_path.stat().st_size>16*1024**2:raise ValueError('Run manifest size bound')
    manifest_bytes=manifest_path.read_bytes();manifest=json.loads(manifest_bytes);proof=manifest['coastal_geometry'];ocean=manifest['spectral_ocean'];fleet=manifest['fleet_provenance']
    if type(time_count)is not int or not 3<=time_count<=129:raise ValueError('Use3..129 finite comparison times')
    if max_error_m is not None and (not math.isfinite(max_error_m) or not 0<max_error_m<=100):raise ValueError('Invalid explicit mesh error acceptance threshold')
    if ocean['model']!='truthtracks_deep_water_jonswap_fft_v2' or not ocean['applied'] or proof['version']!=1:raise ValueError('Unsupported coastal/spectral schema')
    if (type(ocean['grid'])is not int or not 64<=ocean['grid']<=512 or ocean['grid']&(ocean['grid']-1) or
        not 0<=ocean['wind_u10_mps']<=35 or not 100<=ocean['fetch_m']<=1e6 or not 0<=ocean['wind_from_deg']<360 or
        type(ocean['seed'])is not int or not -(2**31)<=ocean['seed']<2**31):raise ValueError('Invalid source ocean scenario')
    payload=bound(folder,proof['file'],proof['sha256'],100*1024**2)
    if proof['file']!='coastal_geometry.bin':raise ValueError('Unexpected coastal geometry filename')
    sections=parse_geometry(payload,proof)
    states,step=load_fleet(folder/'fleet.bin',fleet['binary_sha256'])
    if len(states[0])!=len(fleet['actors']):raise ValueError('Coastal fleet actor layout')
    duration=float(manifest['duration_s'])
    if not 0<duration<=3600 or duration>(len(states)-1)*step+1e-9:raise ValueError('Coastal comparison duration outside actual replay')
    times=np.linspace(0,duration,time_count);points,labels,time_indices=footprints(states,step,fleet['actors'],times);location=locate(points,sections)
    snapshot_time=float(proof['water_time_s']);snapshot_mean=float(proof['mean_water_level_asl_m'])
    if not math.isfinite(snapshot_time) or not 0<=snapshot_time<=duration or not math.isfinite(snapshot_mean):raise ValueError('Coastal geometry snapshot clock/mean-water readback')
    environment=json.loads(bound(folder,fleet['seakeeping_environment_file'],fleet['seakeeping_environment_sha256'],131072))
    forcing=environment['ocean_forcing']
    for key in ('grid','wind_u10_mps','fetch_m','wind_from_deg','seed'):
        if forcing[key]!=ocean[key]:raise ValueError('Rendered field differs from preserved ship-force environment')
    origin_asl=float(environment['origin']['altitude_m']);physical_local=tide_levels(environment,fleet,times)
    if float(proof['water_origin_asl_m'])!=origin_asl:raise ValueError('Coastal snapshot and physical environment altitude origins differ')
    # Matches UE RoundToDouble(x)=floor(x+.5), including negative half ties.
    applied_asl=np.floor((physical_local+origin_asl)*1000+.5)/1000
    base_plane=np.sum(location['vertices'][location['triangles'],2]*location['weights'],axis=1)
    base_plane+=applied_asl[time_indices]-snapshot_mean
    base_error=base_plane-physical_local[time_indices]
    sample_path=folder/'image_samples.csv'
    if not sample_path.is_file() or sample_path.stat().st_size>64*1024**2:raise ValueError('Actual shutter clock file bound')
    sample_bytes=sample_path.read_bytes();actual_times=[]
    for row in csv.DictReader(sample_bytes.decode('utf-8-sig').splitlines()):
        t=float(row['time_s'])
        if not math.isfinite(t) or not 0<=t<=(len(states)-1)*step+1e-9:raise ValueError('Actual shutter time outside represented ocean/fleet interval')
        actual_times.append(t)
    if not actual_times or len(actual_times)>1000000:raise ValueError('Actual shutter clock count bound')
    water_path=folder/'water_levels.csv'
    if not water_path.is_file() or water_path.stat().st_size>64*1024**2:raise ValueError('Actual water readback file bound')
    water_bytes=water_path.read_bytes();water_errors=[]
    for row in csv.DictReader(water_bytes.decode('utf-8-sig').splitlines()):
        key='readback_navd88_m' if 'readback_navd88_m'in row else 'readback_source_datum_m'
        applied_key=key.replace('readback','applied');readback=float(row[key]);applied=float(row[applied_key])
        if not math.isfinite(readback) or not math.isfinite(applied):raise ValueError('Nonfinite water plane readback')
        water_errors.append(readback-applied)
    if not water_errors or max(map(abs,water_errors))>1e-8:raise ValueError('Actual rigid water plane differs from quantized applied mean')
    materials={m['id']:m for m in ocean['materials']};lengths=None;enabled={}
    if len(materials)!=len(ocean['materials']):raise ValueError('Duplicate spectral material identity')
    for kind in set(location['sections']):
        material=materials[kind];actual=np.asarray(material['shader_lengths_m'],float);expected=np.asarray(ocean['lengths_m'],np.float32).astype(float)
        if actual.shape!=(4,) or not np.array_equal(actual,expected):raise ValueError('Actual bound shader lengths differ from declared float32 lengths')
        if lengths is not None and not np.array_equal(actual,lengths):raise ValueError('Coastal materials use different wavelength vectors')
        if material['geometry_lod_enabled'] not in (0,1):raise ValueError('Invalid applied geometry filtering switch')
        lengths=actual;enabled[kind]=material['geometry_lod_enabled']==1
    build=ocean_provenance();params=[ocean[k]for k in ('grid','wind_u10_mps','fetch_m','wind_from_deg','seed')]
    spectrum_source='Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h'
    if ocean['source_sha256'][spectrum_source]!=build['sha256'][spectrum_source]:raise ValueError('Native captured spectrum source differs from independent reference executable')
    temporary_root=ROOT/'Saved/Temp/coastal_geometry_validation';temporary_root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_root) as temporary:
        spectrum_path=Path(temporary)/'source.bin'
        subprocess.run([str(ROOT/'artifacts/tests/ocean_spectrum.exe'),str(spectrum_path),str(params[0]),'0',*map(str,params[1:])],check=True,capture_output=True,timeout=120,cwd=ROOT)
        if spectrum_path.stat().st_size>100*1024**2:raise ValueError('Spectrum source payload bound')
        spectrum_bytes=spectrum_path.read_bytes();reference=read_spectrum(spectrum_path)
    at_zero=evolve(reference,0);cpp_error=max(float(abs(field-row['fields'][0,:,:,0]).max())for field,row in zip(at_zero,reference['rows']))
    if cpp_error>1e-9:raise ValueError('Independent NumPy evolution differs from actual C++ source FFT')
    rendered=np.zeros(len(points));full=np.zeros(len(points));unfiltered=np.zeros(len(points));uv_precision=np.zeros(len(points));clamp_changes=np.zeros(len(points));clock_errors=[];unclamped_peak=0.
    vertices=location['vertices'];edges=location['edges'];fade=location['fade']
    # The submitted vertex transform is double; material arithmetic uses float.
    # Retain the coordinate-rounding delta explicitly rather than hiding it in
    # a fixed acceptance tolerance. Hardware sampler fractions remain unmeasured.
    shader_points=vertices[:,:2].astype(np.float32).astype(float)
    for ti,time in enumerate(times):
        selected=np.flatnonzero(time_indices==ti);tri=location['triangles'][selected];weights=location['weights'][selected]
        vertex_filtered=np.zeros(len(vertices));vertex_raw=np.zeros(len(vertices));vertex_double_uv=np.zeros(len(vertices))
        block=math.floor(float(time)/32)*32;effective=block+float(np.float32(float(time)-block));clock_errors.append(effective-float(time))
        physical_fields=evolve(reference,float(time));effective_fields=physical_fields if effective==float(time) else evolve(reference,effective)
        for ci,(field,physical_field) in enumerate(zip(effective_fields,physical_fields)):
            # Runtime textures and every generated mip store float32. The CPU
            # mip model rounds each box average, without claiming RHI bit identity.
            mips=texture_mips(field)
            vertex_filtered+=sample_height(mips,float(lengths[ci]),shader_points,edges)
            vertex_raw+=sample_height(mips,float(lengths[ci]),shader_points,np.zeros(len(edges)),False)
            vertex_double_uv+=sample_height(mips,float(lengths[ci]),vertices[:,:2],edges)
            full[selected]+=sample_height(height_mips(physical_field),float(reference['lengths'][ci]),points[selected],np.zeros(len(selected)),False)
        limits=location['primitive_wpo_extent_m'][selected]
        raw,raw_clamp,raw_peak=vertex_displacement(vertex_raw,tri,weights,fade,limits)
        filtered,filtered_clamp,filtered_peak=vertex_displacement(vertex_filtered,tri,weights,fade,limits)
        double_uv,_,_=vertex_displacement(vertex_double_uv,tri,weights,fade,limits)
        use_filter=np.asarray([enabled[k]for k in location['sections'][selected]])
        rendered[selected]=np.where(use_filter,filtered,raw);unfiltered[selected]=raw;uv_precision[selected]=filtered-double_uv
        clamp_changes[selected]=np.where(use_filter,filtered_clamp,raw_clamp);unclamped_peak=max(unclamped_peak,raw_peak,filtered_peak)
    error=rendered-full;absolute_error=error+base_error;passed=max_error_m is None or abs(absolute_error).max()<=max_error_m
    per_ship={str(label):dict(displacement_vs_full_field=metrics(error[labels==label]),absolute_surface_vs_physical_water=metrics(absolute_error[labels==label]),
        unfiltered_mesh_vs_full_field=metrics((unfiltered-full)[labels==label]),base_plane_vs_physical_mean=metrics(base_error[labels==label]))for label in np.unique(labels)}
    current_sources=['tools/validate_coastal_geometry.py','tools/ocean_geometry_lod.py','tools/ocean_material.py']
    result=dict(passed=bool(passed),structural_checks_passed=True,version=1,run=str(folder),manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        geometry_sha256=proof['sha256'],fleet_binary_sha256=fleet['binary_sha256'],source_spectrum_sha256=hashlib.sha256(spectrum_bytes).hexdigest(),
        environment_sha256=fleet['seakeeping_environment_sha256'],actual_shutter_clock_sha256=hashlib.sha256(sample_bytes).hexdigest(),actual_water_readback_sha256=hashlib.sha256(water_bytes).hexdigest(),
        current_source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()for name in current_sources},ocean_build=build,
        comparison_times_s=times.tolist(),footprint_samples_per_ship_per_time=15,total_samples=len(points),active_vertices=len(vertices),
        footprint_pattern='5x3 points over +/-45% scenario underwater length/beam body-waterline rectangle, transformed by actual6DOF pose; not an exact wetted hull polygon',
        maximum_incident_edge_recompute_roundoff_bound_m=max(s['spacing_arithmetic_bound_m']for s in sections),
        filtered_surface_vs_full_field=metrics(error),absolute_surface_vs_physical_water=metrics(absolute_error),base_plane_vs_physical_mean=metrics(base_error),
        unfiltered_mesh_vs_full_field=metrics(unfiltered-full),geometry_filter_change=metrics(rendered-unfiltered),
        actual_primitive_wpo_clamp_effect=metrics(clamp_changes),maximum_unclamped_active_vertex_wpo_m=unclamped_peak,
        section_wpo_and_bounds=[dict(kind=s['kind'],component_index=s['component'],section_index=s['section'],primitive_wpo_extent_m=s['primitive_wpo_extent_m'],
            material_wpo_extent_m=s['material_wpo_extent_m'],bounds_extent_m=s['bounds_extent_m'].tolist())for s in sections],
        float32_world_coordinate_effect=metrics(uv_precision),per_ship=per_ship,maximum_Cpp_vs_NumPy_source_FFT_error_m=cpp_error,
        geometry_lod_enabled=enabled,shader_lengths_m=lengths.tolist(),minimum_sampled_shore_fade=float(np.sum(fade[location['triangles']]*location['weights'],axis=1).min()),
        points_with_multiple_intersecting_triangles=location['points_with_multiple_intersecting_triangles'],
        explicit_acceptance_threshold_m=max_error_m,surface_error_accepted=None if max_error_m is None else bool(passed),
        geometry_snapshot_time_s=snapshot_time,geometry_snapshot_mean_water_asl_m=snapshot_mean,
        maximum_effective_compute_clock_rounding_s=float(max(map(abs,clock_errors))),
        actual_shutter_samples=len(actual_times),actual_shutter_time_bounds_s=[min(actual_times),max(actual_times)],
        maximum_actual_water_readback_vs_applied_m=float(max(map(abs,water_errors))),
        actual_GPU_vertex_readback=False,GPU_minus_CPU_height_error_m=None,
        scope='Finite15-point scenario hull-footprint samples at the listed times, actual submitted mesh connectivity/spacing/fade. CPU float32-texture model versus full double source FFT; source C++ FFT independently crosschecked. No continuous hull/time/global maximum, GPU texture/vertex readback, sampler fractional-bit accuracy, shallow-water or measured sea-level calibration.',
        mean_water_translation='Displacement-only error reported separately. Absolute surface includes submitted base mesh Z plus quantized rigid water delta, compared with preserved continuous physical mean water plus full FFT. Captured water readback checked independently; no base/context/tide offset is subtracted from reported absolute error.')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--times',type=int,default=97);parser.add_argument('--max-error-m',type=float);args=parser.parse_args()
    result=validate(args.folder,args.times,args.max_error_m);args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=result['passed'],samples=result['total_samples'],error=result['filtered_surface_vs_full_field'],report=str(args.report))))
    if not result['passed']:raise SystemExit(3)


if __name__=='__main__':main()
