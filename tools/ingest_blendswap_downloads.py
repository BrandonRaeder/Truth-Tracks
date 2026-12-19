"""Stage user-downloaded Blend Swap archives, retaining all license evidence.

No network, browser cookies, source mutation, Unreal admission or license
relabeling. Conflicting notices are review findings, not automatic GPL/CC choices.
"""
import argparse,datetime,hashlib,json,re,shutil,stat,zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def decode_notice(data):
    try:return data.decode('utf-8-sig'),'utf-8'
    except UnicodeDecodeError:
        try:return data.decode('cp1252'),'cp1252'
        except UnicodeDecodeError:return data.decode('utf-8-sig',errors='replace'),'undetermined-with-replacement'

def checked_entries(z):
    entries=z.infolist();assert len(entries)<=4096,'Archive file-count budget exceeded'
    assert sum(i.file_size for i in entries)<=2*1024**3,'Archive uncompressed budget exceeded'
    seen=set()
    for item in entries:
        name=item.filename.replace('\\','/');path=PurePosixPath(name)
        assert not path.is_absolute() and '..' not in path.parts and ':' not in name and path.parts,'Unsafe archive path'
        assert not stat.S_ISLNK(item.external_attr>>16),'Archive symlink is unsupported'
        assert item.file_size<=1024**3 and item.file_size/max(1,item.compress_size)<=1000,'Archive entry budget exceeded'
        key=name.casefold().rstrip('/');assert key not in seen,'Case-insensitive archive path collision';seen.add(key)
        yield item,path

def notices(texts):
    primary=next((value for name,value in texts.items() if Path(name).name.upper()=='BLENDSWAP_LICENSE.TXT'),None)
    if primary is None:return None
    title=re.search(r'Thank you for downloading\s+"(.+?)"\s+by\s+([^\r\n]+)',primary,re.I)
    url=re.search(r'https?://(?:www\.)?blendswap\.com/[^\s]+',primary)
    grant=re.search(r'https?://creativecommons\.org/(?:licenses/([a-z-]+)/([\d.]+)/([^\s]*)|publicdomain/zero/(1\.0)/)',primary,re.I)
    license_id=None;license_url=None
    if grant:
        license_url=grant[0]
        if grant[4]:license_id='CC0-1.0'
        elif not grant[3]:license_id='CC-'+grant[1].upper()+'-'+grant[2]
    elif re.search(r'Creative Commons Zero|CC-0 licensed',primary,re.I):
        license_id='CC0-1.0';license_url='https://creativecommons.org/publicdomain/zero/1.0/'
    else:
        named=re.search(r'Creative Commons Attribution(?![- ](?:Share|Non))\s+(2\.0|2\.5|3\.0|4\.0)\b',primary,re.I)
        if named:
            license_id='CC-BY-'+named[1];license_url='https://creativecommons.org/licenses/by/'+named[1]+'/'
    competing=[name for name,text in texts.items() if name.upper().split('/')[-1]!='BLENDSWAP_LICENSE.TXT' and re.search(r'\bGPL\b|GNU (?:General|Lesser)|CC[- ]BY[- ](?:SA|NC[- ]SA|ND)',text,re.I)]
    return dict(title=title[1].strip() if title else None,author=title[2].strip() if title else None,source_url=url[0] if url else None,
                license_id=license_id,license_url=license_url,competing_notice_files=competing,
                status='independent_grant_review_needed' if competing else 'source_grant_observed_component_review_pending')

def stage(source,root=ROOT):
    with zipfile.ZipFile(source) as z:
        if not any(PurePosixPath(i.filename.replace('\\','/')).name.upper()=='BLENDSWAP_LICENSE.TXT' for i in z.infolist()):return None
        before=digest(source)
        entries=list(checked_entries(z));decoded={i.filename:decode_notice(z.read(i)) for i,p in entries if p.suffix.lower() in ('.txt','.md','.license') and i.file_size<=262144}
        texts={name:value[0] for name,value in decoded.items()}
        rights=notices(texts)
        if rights is None:return None # Do not ingest unrelated personal downloads.
        destination=root/'Saved/AssetReview/blendswap'/before[:20];destination.mkdir(parents=True,exist_ok=True)
        archive=destination/'source.zip'
        if not archive.exists():shutil.copyfile(source,archive)
        assert digest(archive)==before
        files=[]
        for item,relative in entries:
            target=destination/'extracted'/Path(*relative.parts)
            assert target.resolve().is_relative_to(destination.resolve())
            if item.is_dir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            expected=hashlib.sha256(z.read(item)).hexdigest()
            if not target.exists():
                with z.open(item) as incoming,target.open('wb') as outgoing:shutil.copyfileobj(incoming,outgoing,1024*1024)
            assert digest(target)==expected
            files.append(dict(file=target.relative_to(root).as_posix(),sha256=expected,bytes=item.file_size,archive_entry=item.filename))
    assert digest(source)==before,'Original source changed during intake'
    receipt=dict(schema_version=1,archive=dict(file=archive.relative_to(root).as_posix(),sha256=before,bytes=archive.stat().st_size),
                 rights=rights,text_decodings={name:value[1] for name,value in decoded.items()},files=files,blend_files=[f for f in files if f['file'].lower().endswith('.blend')],
                 original_download_unchanged=True,runtime_admitted=False,source_redistribution_review_complete=False)
    (destination/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,default=Path.home()/'Downloads');p.add_argument('--max-archives',type=int,default=500);p.add_argument('--report',type=Path,default=ROOT/'reports/blendswap_intake.json');a=p.parse_args()
    assert 1<=a.max_archives<=500
    results=[];errors=[];seen=set();duplicates=0
    for path in sorted(a.directory.glob('*.zip'),key=lambda p:p.stat().st_mtime,reverse=True)[:a.max_archives]:
        try:
            result=stage(path)
            if result:
                sha=result['archive']['sha256']
                if sha in seen:duplicates+=1
                else:seen.add(sha);results.append(result)
        except (AssertionError,ValueError,OSError,zipfile.BadZipFile) as error:errors.append(dict(file=path.name,error=str(error)))
    report=dict(passed=not errors,archives=len(results),duplicate_downloads=duplicates,results=results,errors=errors,scope='Local source intake and evidence inventory; no runtime or training admission.')
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=report['passed'],archives=len(results),errors=errors)))
