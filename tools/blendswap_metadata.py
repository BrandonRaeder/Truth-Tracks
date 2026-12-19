"""Free metadata-only Blend Swap client; never downloads or admits assets.

Primary API reference: https://blendswap.com/3d-mcp-api/docs
The local DPAPI credential must be created only after explicit user approval.
"""
import argparse,json,re,subprocess,time,unicodedata
from pathlib import Path
from urllib.error import HTTPError,URLError
from urllib.parse import urlencode,urlsplit,urlunsplit
from urllib.request import Request,HTTPRedirectHandler,build_opener
from create_jet_batch_recipes import ROOT,read,save

BYTE_LIMIT=1024**2
KEY_PATTERN=r'bsk_live_[A-Za-z0-9_-]{16,256}'

class MetadataError(ValueError):pass

class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        raise MetadataError('Metadata redirects are disabled; credentials stay on the fixed origin')

def load_key(path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT/'.secrets') or not path.is_file() or path.stat().st_size>4096:
        raise MetadataError('Protected metadata credential unavailable; key approval is required')
    result=subprocess.run(['powershell.exe','-NoProfile','-File',str(ROOT/'tools/blendswap_credential.ps1'),'-Mode','Read','-Path',str(path)],capture_output=True)
    if result.returncode:raise MetadataError('Windows could not unlock the metadata credential')
    try:key=result.stdout.decode('utf-8').strip()
    except UnicodeError:raise MetadataError('Invalid metadata credential encoding') from None
    if not re.fullmatch(KEY_PATTERN,key):raise MetadataError('Invalid metadata credential format')
    return key

def scrub(value,key):
    if isinstance(value,dict):
        return {scrub(k,key):scrub(v,key) for k,v in value.items() if k.casefold() not in {'authorization','api_key','key_token','download_url','preview_urls'}}
    if isinstance(value,list):return [scrub(v,key) for v in value]
    if isinstance(value,str):
        value=re.sub(KEY_PATTERN,'[REDACTED]',value.replace(key,'[REDACTED]'))
        if value.startswith(('https://','http://')):
            parts=urlsplit(value);value=urlunsplit((parts.scheme,parts.netloc,parts.path,'',''))
        return value
    return value

class MetadataClient:
    def __init__(self,key,opener=None,minimum_interval_s=1.1,max_calls=128):
        if not re.fullmatch(KEY_PATTERN,key):raise MetadataError('Invalid metadata credential format')
        self._key=key;self._opener=opener or build_opener(RejectRedirects())
        self.interval=minimum_interval_s;self.max_calls=max_calls;self.calls=0;self.last_request=0.

    def get(self,path,params=None):
        if not re.fullmatch(r'/(?:licenses|assets(?:/[1-9][0-9]{0,9}(?:/files)?)?)',path):
            raise MetadataError('Only free asset/license metadata routes are allowed')
        params=dict(params or {})
        if params and (path!='/assets' or set(params)-{'q','license','format','type','page','per_page'}):
            raise MetadataError('Unsupported metadata filters')
        if any(self._key in str(v) for v in params.values()):raise MetadataError('Credentials must never appear in URLs')
        if self.calls>=self.max_calls:raise MetadataError('Metadata request budget exhausted')
        if self.calls:time.sleep(max(0.,self.interval-(time.monotonic()-self.last_request)))
        query='?'+urlencode(params) if params else ''
        request=Request('https://blendswap.com/api/v1'+path+query,headers={'Authorization':'Bearer '+self._key,'Accept':'application/json','User-Agent':'TruthTracks-Metadata-Review/1'},method='GET')
        self.calls+=1;self.last_request=time.monotonic()
        try:
            with self._opener.open(request,timeout=25) as response:raw=response.read(BYTE_LIMIT+1)
        except HTTPError as error:
            raise MetadataError('Metadata HTTP '+str(error.code)+'; response body omitted') from None
        except (URLError,OSError):raise MetadataError('Metadata request failed; diagnostic body omitted') from None
        if len(raw)>BYTE_LIMIT:raise MetadataError('Metadata response exceeds bounds')
        try:value=json.loads(raw)
        except (ValueError,UnicodeError):raise MetadataError('Invalid metadata JSON') from None
        if not isinstance(value,dict) or 'data' not in value:raise MetadataError('Unexpected metadata envelope')
        return scrub(value,self._key)

def title_key(value):return ''.join(c for c in unicodedata.normalize('NFKC',value).casefold() if c.isalnum())

def file_matches(asset,source):
    # Filename+size is useful corroboration, NOT a cryptographic content match.
    # Intake may rename the saved file to source.blend. Preserve its original
    # download/archive member name when comparing the publisher's file record.
    filename=Path(source.get('archive_entry') or source['file']).name.casefold();size=source['bytes']
    return [f['id'] for f in asset.get('files',[]) if f.get('filename','').casefold()==filename and f.get('size_bytes')==size]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--key-file',default=str(ROOT/'.secrets/blendswap_metadata.dpapi'))
    parser.add_argument('--output',default='reports/blendswap_pending_metadata.json');parser.add_argument('--asset-id',type=int)
    args=parser.parse_args()
    if args.asset_id is not None and not 1<=args.asset_id<=9_999_999_999:parser.error('Asset ID outside bounds')
    client=MetadataClient(load_key(args.key_file))
    licenses=client.get('/licenses')['data'];results=[]
    if args.asset_id is not None:
        results.append(dict(asset=client.get('/assets/'+str(args.asset_id))['data'],decision='metadata_only_not_asset_clearance'))
    else:
        pending=[r for r in read('reports/aircraft_download_queue.json')['models'] if r['status']=='license_evidence_pending']
        for row in pending:
            title=row['title'];found=client.get('/assets',dict(q=title,license='cc0,cc_by',type='model_3d',format='blender',per_page=100))
            exact=[a for a in found['data'] if title_key(a['title'])==title_key(title)]
            item=dict(title=title,source=row['source'],search_count=len(found['data']),exact_title_candidates=[a['id'] for a in exact],decision='manual_identity_and_component_review_required')
            if len(exact)==1:
                asset=client.get('/assets/'+str(exact[0]['id']))['data'];item.update(asset=asset,matching_filename_and_size_file_ids=file_matches(asset,row['source']),content_hash_verified=False)
            results.append(item)
            save(args.output,dict(complete=False,requests=client.calls,results=results,licenses=licenses,scope='Metadata review only; no downloads,costs or asset admission. Current uploader declarations do not prove retroactive relicensing or component ownership.'))
    save(args.output,dict(complete=True,requests=client.calls,results=results,licenses=licenses,downloads=0,credit_spending=0,assets_promoted=0,scope='Free metadata only. Identity,versioned grant/component rights and file/content correspondence require separate review; filename/size is not a hash proof.'))
    print('Metadata records:',len(results),'Requests:',client.calls,'Downloads:0 Assets promoted:0')

if __name__=='__main__':main()
