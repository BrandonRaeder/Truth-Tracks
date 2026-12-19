"""MIT. Resolve the licence of every Content package with the project's own tracer (tools/dataset_attribution_v2.py).

    python tools/release/content_licences.py <repo> <out.json>        (trace every Content package to its licence; minutes)
"""
import collections, json, os, sys, time
ROOT = sys.argv[1]
OUT = sys.argv[2]
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import dataset_attribution_v2 as A2

SKIP = ('AssetReview/', 'Developers/', 'Diagnostics/', 'Collections/')
idx = A2.index(os.path.join(ROOT, 'Saved/Diagnostics/asset_licence_index_v2.json'))
content = os.path.join(ROOT, 'Content')
pkgs = []
for dp, dn, fn in os.walk(content):
    for f in fn:
        if f.endswith(('.uasset', '.umap')):
            rel = os.path.relpath(os.path.join(dp, f), content).replace(os.sep, '/')
            if rel.startswith(SKIP):
                continue
            pkgs.append('/Game/' + rel.rsplit('.', 1)[0])
t0 = time.time()
res = {}
for i, p in enumerate(sorted(pkgs)):
    try:
        r = A2.resolve(p, idx)
    except Exception as e:  # keep going; record the failure
        r = dict(kind='error', license='ERROR', error=repr(e)[:200])
    if r is None:
        res[p] = None
    else:
        res[p] = {k: (sorted(v) if isinstance(v, set) else v) for k, v in r.items() if k in ('license', 'kind', 'title', 'source', 'author', 'attribution', 'licence_records', 'sources', 'evidence', 'where', 'license_url')}
    if i % 1000 == 0:
        print(i, len(pkgs), round(time.time() - t0), flush=True)
json.dump(res, open(OUT, 'w'), indent=1, default=str)
c = collections.Counter((v or {}).get('license', 'UNRESOLVED') for v in res.values())
for k, v in c.most_common(60):
    print(v, k)
um = collections.Counter('/'.join(p.split('/')[2:4]) for p, v in res.items() if v is None)
print('--- unresolved by folder')
for k, v in um.most_common(40):
    print(v, k)
