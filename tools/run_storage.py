"""Lossless immutable snapshot sharing and checksum-verified run relocation.

Original TruthTracks code, MIT; see ASSET_PIPELINE_LICENSE. No image/track or
recording deletion. The PowerShell caller performs the checked junction swap.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import uuid
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=re.compile(r'\d{8}T\d{6}_[0-9A-Fa-f]{8}')
IMMUTABLE=('scene.json','fleet_visuals.json','flight_profile_library.json')
CACHE_MARKER={'version':1,'purpose':'TruthTracks immutable run snapshots'}


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def identity(path):
    s=Path(path).stat();return s.st_dev,s.st_ino


def reparse(path):
    p=Path(path)
    return p.is_symlink() or (getattr(p,'is_junction',lambda:False)())


def replace_link(source,target):
    """Atomic replacement only after independent full-content equality."""
    source,target=Path(source),Path(target)
    temporary=target.with_name('.ttlink_'+uuid.uuid4().hex)
    mode=target.stat().st_mode
    try:
        os.link(source,temporary)
        if not mode & stat.S_IWRITE:target.chmod(mode|stat.S_IWRITE)
        os.replace(temporary,target)
    except BaseException:
        if temporary.exists():temporary.unlink()
        if target.exists():target.chmod(mode)
        raise


def deduplicate(root,selected=None):
    root=Path(root).resolve(strict=True)
    # Cache is a sibling on the same physical volume, also when Runs is a
    # junction. It never appears as a spurious new run in old capture tools.
    cache=root.parent/'RunSnapshots';marker=cache/'.storage-format.json'
    if cache.exists():
        if reparse(cache) or not marker.is_file() or json.loads(marker.read_bytes())!=CACHE_MARKER:
            raise ValueError('Unknown snapshot cache; refusing to modify it')
    else:
        cache.mkdir();save(marker,CACHE_MARKER)
    folders=list(root.iterdir()) if selected is None else [Path(p).resolve(strict=True) for p in selected]
    checked=set();results=[];logical=0;linked=0
    for folder in folders:
        if not RUN.fullmatch(folder.name):
            if selected is not None:raise ValueError('Not a recording directory')
            continue
        if not folder.is_dir() or reparse(folder) or folder.resolve().parent!=root:
            raise ValueError('Run directory leaves the selected root')
        for name in IMMUTABLE:
            path=folder/name
            if not path.exists():continue
            if reparse(path) or not path.is_file():raise ValueError('Snapshot must be a regular file')
            before=path.stat();sha=digest(path);after=path.stat()
            if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
                raise ValueError('Snapshot changed during hashing')
            logical+=after.st_size
            candidates=sorted(cache.glob(sha+'.*.json'))
            same=next((p for p in candidates if identity(p)==identity(path)),None)
            if same is not None:
                results.append(dict(file=str(path),sha256=sha,bytes=after.st_size,shared=True,already_shared=True));continue
            chosen=None
            for obj in candidates:
                if reparse(obj):raise ValueError('Reparse point in immutable cache')
                if str(obj) not in checked:
                    if digest(obj)!=sha:raise ValueError('Corrupt snapshot cache object')
                    checked.add(str(obj))
                # NTFS permits at most1024 links. Shard before reaching it.
                if obj.stat().st_nlink<900:chosen=obj;break
            if chosen is None:
                chosen=cache/(sha+f'.{len(candidates):04d}.json')
                if chosen.exists():raise ValueError('Unexpected snapshot shard collision')
                os.link(path,chosen);checked.add(str(chosen))
            else:
                replace_link(chosen,path);linked+=after.st_size
            chosen.chmod(stat.S_IREAD)
            assert identity(path)==identity(chosen) and path.stat().st_size==after.st_size
            results.append(dict(file=str(path),sha256=sha,bytes=after.st_size,shared=True,already_shared=False))
        if len(results) and len(results)%300==0:print('SNAPSHOTS_SHARED',len(results),flush=True)
    return dict(passed=True,root=str(root),cache=str(cache),files=results,logical_snapshot_bytes=logical,
                duplicate_bytes_relinked=linked,scope='Only byte-identical immutable scene/catalog/profile snapshots share read-only storage. All frames,tracks,manifests and recordings retained.')


def tree_index(roots):
    """Hash each physical inode once, while accounting for every path."""
    rows=[];hashed={}
    for label,root in roots.items():
        root=Path(root).resolve(strict=True)
        for base,dirs,files in os.walk(root):
            for name in dirs:
                if reparse(Path(base)/name):raise ValueError('Nested reparse directory refused')
            for name in sorted(files):
                path=Path(base)/name
                if reparse(path):raise ValueError('Nested reparse file refused')
                before=path.stat();key=(before.st_dev,before.st_ino)
                if key not in hashed:hashed[key]=digest(path)
                after=path.stat()
                if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):raise ValueError('Source file changed')
                rows.append(dict(tree=label,relative=path.relative_to(root).as_posix(),bytes=after.st_size,sha256=hashed[key],inode=f'{key[0]}:{key[1]}'))
    rows.sort(key=lambda r:(r['tree'],r['relative']))
    tree_sha=hashlib.sha256(json.dumps([{k:v for k,v in r.items() if k!='inode'} for r in rows],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    unique_sizes={r['inode']:r['bytes'] for r in rows}
    return dict(files=rows,tree_sha256=tree_sha,logical_bytes=sum(r['bytes'] for r in rows),unique_inode_bytes=sum(unique_sizes.values()),physical_files_hashed=len(hashed))


def copy_verified(source,destination,report):
    source=Path(source).resolve(strict=True);destination=Path(destination).absolute()
    if source==destination.resolve() or destination.resolve().is_relative_to(source) or source.is_relative_to(destination.resolve()):
        raise ValueError('Source/destination overlap')
    src={'runs':source};dst={'runs':destination}
    if (source.parent/'RunSnapshots').exists():
        src['cache']=source.parent/'RunSnapshots';dst['cache']=destination.parent/'RunSnapshots'
    if any(reparse(p) for p in (destination,*destination.parents) if p.exists()):raise ValueError('Destination ancestor may not redirect the authorized path')
    if any(reparse(p) for p in dst.values() if p.exists()):raise ValueError('Destination may not be a reparse directory')
    index=tree_index(src);marker=destination.parent/'.truthtracks-runs-migration.json'
    ownership=dict(version=1,project=str(ROOT),source=str(source),tree_sha256=index['tree_sha256'])
    if any(p.exists() and any(p.iterdir()) for p in dst.values()):
        if not marker.exists() or json.loads(marker.read_bytes())!=ownership:raise ValueError('Destination contains unowned data')
    destination.parent.mkdir(parents=True,exist_ok=True);save(marker,ownership)
    for p in dst.values():p.mkdir(exist_ok=True)
    expected={(r['tree'],r['relative']) for r in index['files']}
    for label,folder in dst.items():
        for p in folder.rglob('*'):
            if reparse(p):raise ValueError('Unexpected destination reparse point')
            if p.is_file() and (label,p.relative_to(folder).as_posix()) not in expected:raise ValueError('Unexpected destination file')
    if shutil.disk_usage(destination.parent).free<index['unique_inode_bytes']+1024**3:raise ValueError('Insufficient destination space')
    first={};copied=0
    for i,row in enumerate(index['files']):
        original=src[row['tree']]/row['relative'];target=dst[row['tree']]/row['relative'];target.parent.mkdir(parents=True,exist_ok=True)
        # Deduplicate only the D: copy of explicitly immutable snapshots.
        # The source tree, including its attributes, stays untouched.
        share_key=('content:'+row['sha256'] if Path(row['relative']).name in IMMUTABLE else row['inode'])
        representative=first.get(share_key)
        if representative is None:
            if target.exists() and digest(target)!=row['sha256']:
                # Only our explicit, matching migration destination is resumed.
                target.chmod(target.stat().st_mode|stat.S_IWRITE);target.unlink()
            if not target.exists():shutil.copy2(original,target)
            if digest(target)!=row['sha256']:raise ValueError('Copied file checksum mismatch')
            first[share_key]=target;copied+=row['bytes']
        elif not target.exists():os.link(representative,target)
        elif identity(target)!=identity(representative):
            if digest(target)!=row['sha256']:raise ValueError('Existing destination differs')
            replace_link(representative,target)
        if i%2000==0:print('COPY_VERIFIED_PATHS',i,'UNIQUE_GIB',round(copied/1024**3,2),flush=True)
    proof=tree_index(dst)
    if proof['tree_sha256']!=index['tree_sha256']:raise ValueError('Whole destination tree differs')
    result=dict(passed=True,source=str(source),destination=str(destination),source_cache=str(src['cache']) if 'cache' in src else None,destination_cache=str(dst['cache']) if 'cache' in dst else None,
                source_index=index,destination_index=proof,all_paths_bytes_equal=True,all_recordings_retained=True)
    save(report,result);print('COPY_CHECKSUMS_PASSED',len(index['files']),'PATHS',flush=True)
    return result


def verify_alias(root,report):
    report=json.loads(Path(report).read_bytes());root=Path(root)
    if root.resolve()!=Path(report['destination']).resolve():raise ValueError('Run junction points to unexpected destination')
    roots=dict(runs=root)
    if report.get('source_cache'):
        cache=root.parent/'RunSnapshots'
        if cache.resolve()!=Path(report['destination_cache']).resolve():raise ValueError('Cache junction points to unexpected destination')
        roots['cache']=cache
    proof=tree_index(roots)
    if proof['tree_sha256']!=report['source_index']['tree_sha256']:raise ValueError('Compatibility paths differ from original source')
    return dict(passed=True,paths=len(proof['files']),tree_sha256=proof['tree_sha256'],root=str(root),physical_root=str(root.resolve()))


def verify_recorded_tree(report,source=False):
    record=json.loads(Path(report).read_bytes())
    roots=dict(runs=Path(record['source' if source else 'destination']))
    cache=record.get('source_cache' if source else 'destination_cache')
    if cache:roots['cache']=Path(cache)
    proof=tree_index(roots)
    if proof['tree_sha256']!=record['source_index']['tree_sha256']:raise ValueError('Recording tree changed after copy verification')
    return dict(passed=True,paths=len(proof['files']),tree_sha256=proof['tree_sha256'],scope='Original source' if source else 'Independent D: copy')


def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['deduplicate','copy','verify','verify-source','verify-copy']);p.add_argument('--root',type=Path,default=ROOT/'Saved/Runs');p.add_argument('--destination',type=Path);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.operation in ('deduplicate','copy'):
        from run_coastal_optical_checks import processes
        assert not processes(),'Close Unreal before whole-archive maintenance'
    if a.operation=='deduplicate':result=deduplicate(a.root);save(a.report,result);print('SNAPSHOT_DEDUPLICATION_PASSED',len(result['files']),round(result['duplicate_bytes_relinked']/1024**3,3),'GIB_RELINKED',flush=True)
    elif a.operation=='copy':
        if a.destination is None:p.error('copy requires --destination')
        copy_verified(a.root,a.destination,a.report)
    elif a.operation in ('verify-source','verify-copy'):print(json.dumps(verify_recorded_tree(a.report,source=a.operation=='verify-source')),flush=True)
    else:print(json.dumps(verify_alias(a.root,a.report)),flush=True)


if __name__=='__main__':main()
