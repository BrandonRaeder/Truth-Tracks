"""MIT. Bounded Sketchfab Data API v3 fetch of downloadable CC0 / CC-BY models.

The API token is read only here from .secrets/sketchfab_token.txt and is never printed,
logged or written anywhere. Each model's licence is re-checked on its detail record before
download; CC-BY models get an attribution record. Hosts are allowlisted and sizes budgeted.

Usage: fetch_sketchfab.py plan  "<query>" [--count 3]   (search only, writes candidates)
       fetch_sketchfab.py fetch "<query>" [--count 3] [--max-mb 250]
       fetch_sketchfab.py fetch-uid <uid> [--category NAME] [--max-mb 250]   (one curated model, same checks)
"""
import argparse
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/assets/sketchfab_v1'
API = 'https://api.sketchfab.com/v3'
ALLOWED_LICENSES = {'cc0': 'CC0-1.0', 'by': 'CC-BY-4.0'}
ALLOWED_HOSTS = ('api.sketchfab.com', 'sketchfab.com', 'media.sketchfab.com', 'sketchfab-prod-media.s3.amazonaws.com')
TOTAL_BUDGET = 2 * 1024 ** 3


def token():
    value = (ROOT / '.secrets/sketchfab_token.txt').read_text(encoding='utf-8').strip()
    if not value or any(c.isspace() for c in value):
        raise SystemExit('Sketchfab token file is empty or malformed')
    return value


def host_ok(url):
    host = urllib.parse.urlparse(url).hostname or ''
    return urllib.parse.urlparse(url).scheme == 'https' and any(host == h or host.endswith('.' + h) for h in ALLOWED_HOSTS)


def get_json(url, auth=True):
    if not host_ok(url):
        raise ValueError('Host not allowlisted: ' + urllib.parse.urlparse(url).hostname)
    request = urllib.request.Request(url, headers={'Authorization': 'Token ' + token()} if auth else {})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 4:
                raise
            wait = error.headers.get('Retry-After')
            time.sleep(min(int(wait) if wait and wait.isdigit() else 30 * (attempt + 1), 300))


def search_license(model):
    lic = model.get('license')
    if isinstance(lic, dict):
        return lic.get('slug') or model.get('_searched_license')
    return model.get('_searched_license')


def thumbnail_url(model):
    images = sorted((model.get('thumbnails') or {}).get('images') or [], key=lambda i: abs((i.get('width') or 0) - 640))
    return next((i['url'] for i in images if i.get('url') and host_ok(i['url'])), None)


def archive_mb(model):
    archives = model.get('archives') or {}
    return {k: round((v or {}).get('size', 0) / 1024 ** 2, 1) for k, v in archives.items() if isinstance(v, dict) and v.get('size')}


def search(query, count):
    results = []
    for slug in ALLOWED_LICENSES:
        params = urllib.parse.urlencode(dict(type='models', q=query, downloadable='true', license=slug, count=24, sort_by='-likeCount'))
        results += [dict(m, _searched_license=slug) for m in get_json(f'{API}/search?{params}')['results']]
    seen, out = set(), []
    for model in results:
        if model['uid'] in seen:
            continue
        seen.add(model['uid'])
        out.append(dict(uid=model['uid'], name=model['name'], license=search_license(model), faces=model.get('faceCount'),
                        likes=model.get('likeCount'), author=(model.get('user') or {}).get('displayName'), url=model.get('viewerUrl'),
                        tags=[t.get('name') for t in model.get('tags') or []][:20],
                        description=' '.join((model.get('description') or '').split())[:300],
                        thumbnail=thumbnail_url(model), archive_mb=archive_mb(model),
                        staff_pick=bool(model.get('staffpickedAt'))))
    out.sort(key=lambda m: (-(m['likes'] or 0)))
    return out[: count * 3]


def fetch(model, max_bytes, spent):
    detail = get_json(f'{API}/models/{model["uid"]}')
    slug = (detail.get('license') or {}).get('slug')
    if slug not in ALLOWED_LICENSES or not detail.get('isDownloadable'):
        return dict(uid=model['uid'], skipped='licence ' + str(slug) + ' not allowed or not downloadable')
    links = get_json(f'{API}/models/{model["uid"]}/download')
    kind = 'gltf' if links.get('gltf') else 'glb'
    archive = links.get(kind)
    if not archive or not host_ok(archive['url']):
        return dict(uid=model['uid'], skipped='no allowlisted glTF download')
    size = int(archive.get('size') or 0)
    if size <= 0 or size > max_bytes or spent + size > TOTAL_BUDGET:
        return dict(uid=model['uid'], skipped=f'size {size} outside budget')
    folder = OUT / model['uid']; folder.mkdir(parents=True, exist_ok=True)
    path = folder / ('model.zip' if kind == 'gltf' else 'model.glb')
    with urllib.request.urlopen(urllib.request.Request(archive['url']), timeout=600) as response, path.open('wb') as stream:
        read = 0
        while chunk := response.read(1 << 20):
            read += len(chunk)
            if read > size * 1.05 + 1024:
                raise ValueError('Download exceeded declared size')
            stream.write(chunk)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if kind == 'gltf':
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                target = (folder / 'extracted' / member).resolve()
                if not str(target).startswith(str((folder / 'extracted').resolve())):
                    raise ValueError('Unsafe archive path')
            z.extractall(folder / 'extracted')
    author = (detail.get('user') or {})
    record = dict(uid=model['uid'], name=detail.get('name'), license=ALLOWED_LICENSES[slug], license_label=(detail.get('license') or {}).get('label'),
                  author=author.get('displayName'), author_profile=author.get('profileUrl'), source_url=detail.get('viewerUrl'),
                  attribution=f'"{detail.get("name")}" by {author.get("displayName")} ({detail.get("viewerUrl")}), {ALLOWED_LICENSES[slug]}',
                  faces=detail.get('faceCount'), vertices=detail.get('vertexCount'), archive_kind=kind,
                  tags=[t.get('name') for t in detail.get('tags') or []], thumbnail=thumbnail_url(detail), archive_bytes=read, archive_sha256=digest, fetched_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (folder / 'provenance.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return record


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['plan', 'fetch', 'fetch-uid']); p.add_argument('query')
    p.add_argument('--count', type=int, default=3); p.add_argument('--max-mb', type=int, default=250)
    p.add_argument('--category', default=None); a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / 'catalog_v1.json'
    catalog = json.loads(log.read_text(encoding='utf-8')) if log.exists() else dict(models={}, searches=[])
    if a.mode == 'fetch-uid':
        uid = a.query.strip()
        if not (len(uid) == 32 and all(c in '0123456789abcdef' for c in uid)):
            raise SystemExit('fetch-uid expects a 32-character lowercase hex Sketchfab uid')
        if uid in catalog['models']:
            print(json.dumps(dict(uid=uid, skipped='already fetched')))
        else:
            spent = sum(m.get('archive_bytes', 0) for m in catalog['models'].values())
            record = fetch(dict(uid=uid), a.max_mb * 1024 ** 2, spent)
            print(json.dumps({k: record.get(k) for k in ('uid', 'name', 'license', 'faces', 'archive_bytes', 'skipped')}))
            if 'skipped' not in record:
                catalog['models'][uid] = dict(record, query='fetch-uid', category=a.category)
        candidates = None
    else:
        candidates = search(a.query, a.count)
        catalog['searches'].append(dict(query=a.query, mode=a.mode, candidates=candidates))
    if a.mode == 'fetch-uid':
        pass
    elif a.mode == 'fetch':
        spent = sum(m.get('archive_bytes', 0) for m in catalog['models'].values()); got = 0
        for model in candidates:
            if got >= a.count:
                break
            if model['uid'] in catalog['models']:
                continue
            record = fetch(model, a.max_mb * 1024 ** 2, spent)
            print(json.dumps({k: record.get(k) for k in ('uid', 'name', 'license', 'skipped')}))
            if 'skipped' not in record:
                catalog['models'][model['uid']] = dict(record, query=a.query); spent += record['archive_bytes']; got += 1
    else:
        for model in candidates:
            print(json.dumps(model))
    log.write_text(json.dumps(catalog, indent=2) + '\n', encoding='utf-8')
    lines = ['# Sketchfab model attributions', ''] + [f'- {m["attribution"]}' for m in catalog['models'].values()]
    (OUT / 'ATTRIBUTION.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
