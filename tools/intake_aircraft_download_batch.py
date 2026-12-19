"""Incremental private intake of downloaded Blender models, including loose files.

Preserve the prior batch and source downloads. Deduplicate by content, retain
unverified grants as pending, and never admit an asset to the runtime catalog.
"""
import argparse
import datetime
import json
import html
import re
import shutil
import zipfile
from pathlib import Path
from ingest_blendswap_downloads import ROOT,checked_entries,decode_notice,digest,notices,stage


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def pending_rights(source):
    return dict(title=re.sub(r' \(\d+\)$','',source.stem),author=None,source_url=None,
                license_id=None,license_url=None,competing_notice_files=[],
                status='license_evidence_pending',user_reported_license_family='CC; exact grant and attribution unverified')


def portable_component(value):
    # Percent-encode Windows-invalid characters reversibly. Preserve the original
    # archive name in the receipt; never normalize a traversal path into safety.
    value=re.sub(r'[%<>:"|?*\x00-\x1f]',lambda m:'%'+format(ord(m[0]),'02X'),value)
    value=re.sub(r'[ .]+$',lambda m:''.join('%'+format(ord(c),'02X') for c in m[0]),value)
    if re.match(r'^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)',value,re.I):value='%'+format(ord(value[0]),'02X')+value[1:]
    return value


def html_grant(texts):
    found=[]
    for name,text in texts.items():
        if not name.lower().endswith(('.html','.htm')) or 'license' not in name.lower():continue
        title=re.search(r'<title>(.*?) by (.*?) - (\d+) - Creative Commons License</title>',text,re.S|re.I)
        newer=re.search(r'<title>(\d+) - (.*?) - Downloaded from Blend Swap</title>',text,re.S|re.I)
        block=re.search(r'<(?:div|article)\s+class=[\"\x27]license[\"\x27][^>]*>(.*?)</(?:div|article)>',text,re.S|re.I)
        if not (title or newer) or not block:continue
        model_title,author,identifier=(title[1],html.unescape(title[2]).strip(),title[3]) if title else (newer[2],None,newer[1])
        links=re.findall(r'href=[\"\x27](https?://creativecommons\.org/(?:licenses/[a-z-]+/[\d.]+/?|publicdomain/zero/1\.0/?))[\"\x27]',block[1],re.I)
        if len(set(links))!=1:continue
        url=links[0];match=re.search(r'/licenses/([a-z-]+)/([\d.]+)',url)
        grant='CC-'+match[1].upper()+'-'+match[2] if match else 'CC0-1.0'
        competing=[n for n,t in texts.items() if not n.lower().endswith(('.html','.htm')) and re.search(r'\bGPL\b|GNU (?:General|Lesser)|CC[- ]BY[- ](?:SA|NC[- ]SA|ND)',t,re.I)]
        found.append(dict(title=html.unescape(model_title).strip(),author=author,
                          source_url='http://www.blendswap.com/blends/view/'+identifier,license_id=grant,license_url=url,
                          competing_notice_files=competing,license_evidence_files=[name],
                          status='independent_grant_review_needed' if competing else 'source_grant_observed_component_review_pending'))
    # Ambiguous source notices need human review, never pick the easiest grant.
    return found[0] if len(found)==1 else None


def stage_unverified(source,root):
    before=digest(source);folder=root/'Saved/AssetReview/downloads'/before[:20]
    folder.mkdir(parents=True,exist_ok=True)
    archive=folder/('source'+source.suffix.lower())
    if not archive.exists():shutil.copyfile(source,archive)
    assert digest(archive)==before
    files=[];texts={}
    if source.suffix.lower()=='.zip':
        with zipfile.ZipFile(source) as z:
            entries=list(checked_entries(z))
            for item,relative in entries:
                target=folder/'extracted'/Path(*(portable_component(p) for p in relative.parts))
                assert target.resolve().is_relative_to(folder.resolve())
                if item.is_dir():target.mkdir(parents=True,exist_ok=True);continue
                target.parent.mkdir(parents=True,exist_ok=True)
                import hashlib
                expected=hashlib.sha256(z.read(item)).hexdigest()
                if not target.exists():
                    with z.open(item) as incoming,target.open('wb') as outgoing:shutil.copyfileobj(incoming,outgoing)
                assert digest(target)==expected
                files.append(dict(file=target.relative_to(root).as_posix(),sha256=expected,bytes=item.file_size,archive_entry=item.filename))
                if relative.suffix.lower() in ('.txt','.md','.license','.html','.htm') and item.file_size<=262144:
                    texts[item.filename]=decode_notice(z.read(item))[0]
    else:
        files=[dict(file=archive.relative_to(root).as_posix(),sha256=before,bytes=archive.stat().st_size,archive_entry=source.name)]
    assert digest(source)==before
    receipt=dict(schema_version=1,archive=dict(file=archive.relative_to(root).as_posix(),sha256=before,bytes=archive.stat().st_size),
                 source_container=source.suffix.lower().lstrip('.'),download_name=source.name,rights=notices(texts) or html_grant(texts) or pending_rights(source),
                 files=files,blend_files=[f for f in files if f['file'].lower().endswith('.blend')],
                 original_download_unchanged=True,runtime_admitted=False,source_redistribution_review_complete=False)
    save(folder/'receipt.json',receipt);return receipt


def collect(directory,baseline,root=ROOT):
    known_archives={r['archive']['sha256'] for r in baseline['results']}
    known_blends={b['sha256'] for r in baseline['results'] for b in r['blend_files']}
    results=[];duplicates=[];errors=[]
    # Archives first so a loose model also present in an archive inherits its
    # stronger evidence record instead of creating a second unlicensed candidate.
    paths=sorted(directory.glob('*.zip'))+sorted(directory.glob('*.blend'))
    for source in paths:
        try:
            if source.suffix.lower()=='.zip':
                with zipfile.ZipFile(source) as z:
                    if not any(n.lower().endswith('.blend') for n in z.namelist()):continue
                    has_notice=any(Path(n.replace('\\','/')).name.upper()=='BLENDSWAP_LICENSE.TXT' for n in z.namelist())
            else:has_notice=False
            sha=digest(source)
            if sha in known_archives or (source.suffix.lower()=='.blend' and sha in known_blends):
                duplicates.append(dict(file=source.name,sha256=sha,reason='Previously inventoried source content'));continue
            row=stage(source,root) if has_notice else stage_unverified(source,root)
            assert row and row['blend_files']
            novel=[b for b in row['blend_files'] if b['sha256'] not in known_blends]
            known_archives.add(sha)
            if not novel:
                duplicates.append(dict(file=source.name,sha256=sha,reason='Archive contains only previously inventoried model content'));continue
            row=dict(row,download_name=source.name,new_model_files=novel)
            results.append(row);known_blends.update(b['sha256'] for b in row['blend_files'])
        except (AssertionError,ValueError,OSError,zipfile.BadZipFile) as error:
            errors.append(dict(file=source.name,error=str(error)))
    return dict(passed=not errors,classification='private_intake',updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                containers=len(results),unique_new_models=sum(len(r['new_model_files']) for r in results),
                observed_grant_containers=sum(r['rights']['license_id'] is not None for r in results),
                pending_grant_containers=sum(r['rights']['license_id'] is None for r in results),
                results=results,duplicates=duplicates,errors=errors,
                scope='Private staging and deduplicated inventory only; no license selection, redistribution, training or runtime admission.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,default=Path.home()/'Downloads')
    p.add_argument('--baseline',type=Path,default=ROOT/'reports/blendswap_intake.json')
    p.add_argument('--report',type=Path,default=ROOT/'reports/aircraft_download_batch2_intake.json');a=p.parse_args()
    baseline=json.loads(a.baseline.read_bytes());assert baseline['passed']
    result=collect(a.directory,baseline);result['baseline']=dict(file=a.baseline.relative_to(ROOT).as_posix(),sha256=digest(a.baseline))
    save(a.report,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('results','duplicates')}),flush=True)
    raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':main()
