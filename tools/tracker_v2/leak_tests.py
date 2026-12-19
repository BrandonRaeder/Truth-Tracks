"""MIT. Label-contamination tests for the tracker_v2 input side (ocean_easy_v1). Prints a report and writes JSON.

    python tools/tracker_v2/leak_tests.py $TT_WORK_ROOT/Dataset/ocean_easy_v1 pilot,pilot2 [--out report.json] [--device cuda]

T1 the input builder gives bit-identical output for a copy of the clip that has NO labels/ and NO truth/ folder
T2 sar_meta.json: no per-ship keys or values; same key structure and array lengths whatever the ship count
T3 relocated power (product 5) on empty clips: no compact blobs (compared with ship clips)
T4 a probe on metadata only (every numeric leaf of sar_meta) cannot predict ship count or ship position (cross-validated)
T5 scoring detections against the labels of ANOTHER clip drops the metrics to chance
T6 true positions are not predictable from the scene layout: position statistics relative to the scene centre / aim point / look
T7 other checks: source scan of inputs.py for forbidden paths, file sizes versus ship count, sea level versus ship count
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs as I  # noqa: E402

FORBIDDEN = ('ship', 'target', 'truth', 'label', 'footprint', 'signature', 'v_los', 'vlos', 'model', 'hull', 'wake', 'shadow', 'track',
             'heading', 'speed_command', 'seed', 'attempt', 'detect')
ALLOWED_KEYS_WITH_FORBIDDEN_SUBSTR = {'platform_speed_mps', 'unambiguous_los_speed_mps', 'ati_phase_rad_per_mps_los', 'shift_en_m_per_mps_los'}


def leaves(x, pre=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, pre + '/' + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, pre + '/%d' % i)
    else:
        yield pre, x


def keys_of(x, pre=''):
    out = set()
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(pre + '/' + str(k))
            out |= keys_of(v, pre + '/' + str(k))
    elif isinstance(x, list):
        out.add(pre + '[%d]' % len(x))
        for v in x[:1]:
            out |= keys_of(v, pre + '[]')
    return out


def ridge_cv(X, y, folds=5, lam=1.0, seed=0):
    """cross-validated ridge regression; returns R^2 of the held-out predictions"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    pred = np.zeros_like(y, dtype=float)
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = np.c_[(X[tr] - mu) / sd, np.ones(len(tr))]
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y[tr])
        pred[te] = np.c_[(X[te] - mu) / sd, np.ones(len(te))] @ w
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - pred) ** 2).sum() / max(ss, 1e-12)), pred


def knn_cv(X, y, k=5, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    pred = np.zeros_like(y, dtype=float)
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        d = ((Xs[te][:, None] - Xs[tr][None]) ** 2).sum(-1)
        nn = np.argsort(d, 1)[:, :k]
        pred[te] = y[tr][nn].mean(1)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - pred) ** 2).sum() / max(ss, 1e-12)), pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('splits')
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max-product-clips', type=int, default=24)
    ap.add_argument('--meta-only', action='store_true', help='only the tests that need no GPU and no arrays: T2, T4, T6, T7')
    a = ap.parse_args()
    root = Path(a.root)
    clips = [c for sp in a.splits.split(',') for c in sorted((root / sp / 'clips').glob('c*')) if (c / 'state.json').is_file()]
    rep = dict(n_clips=len(clips), splits=a.splits)
    print('clips:', len(clips))
    # label-side facts, used ONLY to score the tests
    facts = []
    for c in clips:
        lab = json.loads((c / 'labels/labels.json').read_text())
        pos = [s['frames'][lab['n_frames'] // 2]['centre_enu_m'][:2] for s in lab['ships']]
        facts.append(dict(n=len(lab['ships']), pos=np.array(pos) if pos else np.zeros((0, 2))))
    nship = np.array([f['n'] for f in facts])

    # ---------------- T1 bit-identical without labels / truth
    sea = []
    if a.meta_only:
        print('T1, T3, T5 skipped (--meta-only)')
    c = next((c for c, f in zip(clips, facts) if f['n'] > 0), clips[0])
    tmp = Path(tempfile.mkdtemp(dir=str(root), prefix='_leaktest_'))
    try:
      if not a.meta_only:
          (tmp / 'sar').mkdir()
          for nm in ('ch1.npy', 'ch2.npy'):
              try:
                  os.link(c / 'sar' / nm, tmp / 'sar' / nm)
              except OSError:
                  shutil.copy2(c / 'sar' / nm, tmp / 'sar' / nm)
          shutil.copy2(c / 'sar/sar_meta.json', tmp / 'sar/sar_meta.json')
          hs = []
          # run on the CPU: GPU scatter-add and FFT are not bit-reproducible run to run, which would hide or fake a difference.
          # The original folder is processed twice as a control.
          for d in (c, tmp, c):
              ec = I.EasyClip(d)
              idx = [4, 9]
              z1, z2 = ec.frames(idx, 'cpu')
              x, info = I.classical_products(z1, z2, ec.geometry(idx, 'cpu'))
              hs.append((hashlib.sha256(x.numpy().tobytes()).hexdigest(), hashlib.sha256(ec.geom_vector().tobytes()).hexdigest(), info['sea_db']))
              del x, z1, z2
          rep['T1'] = dict(clip=str(c), with_labels=hs[0][0][:16], without_labels_and_truth=hs[1][0][:16], identical=bool(hs[0] == hs[1]),
                           control_same_folder_twice_identical=bool(hs[0] == hs[2]), folders_in_copy=sorted(p.name for p in tmp.iterdir()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not a.meta_only:
      print('T1 products bit-identical with labels/ and truth/ absent (CPU):', rep['T1']['identical'], rep['T1']['with_labels'], rep['T1']['without_labels_and_truth'], '| control, same folder twice:', rep['T1']['control_same_folder_twice_identical'], '| folders in the copy:', rep['T1']['folders_in_copy'])

    # ---------------- T2 sar_meta has no per-ship content
    bad_keys, structs, sizes = set(), {}, []
    for c, f in zip(clips, facts):
        txt = (c / 'sar/sar_meta.json').read_text()
        m = json.loads(txt)
        sizes.append(len(txt))
        for k, v in leaves(m):
            last = k.split('/')[-1]
            key_l = k.lower()
            if any(w in key_l for w in FORBIDDEN) and not any(ok in k for ok in ALLOWED_KEYS_WITH_FORBIDDEN_SUBSTR) and not last.isdigit():
                bad_keys.add(k)
        structs.setdefault(frozenset(keys_of(m)), []).append(f['n'])
    r_size = float(np.corrcoef(sizes, nship)[0, 1]) if nship.std() > 0 and np.std(sizes) > 0 else 0.0
    rep['T2'] = dict(forbidden_keys=sorted(bad_keys), distinct_key_structures=len(structs), structures_by_ship_count=[sorted(set(v)) for v in structs.values()],
                     corr_meta_bytes_vs_ship_count=r_size)
    print('T2 sar_meta: forbidden keys %s; distinct key structures %d (ship counts per structure %s); corr(meta bytes, ship count) %.3f'
          % (sorted(bad_keys) or 'none', len(structs), rep['T2']['structures_by_ship_count'], r_size))

    # ---------------- T3 relocated power on empty clips, T7 sea level
    sel = [] if a.meta_only else [i for i in range(len(clips)) if facts[i]['n'] == 0][:a.max_product_clips // 2]
    sel += [] if a.meta_only else [i for i in range(len(clips)) if facts[i]['n'] > 0][:a.max_product_clips - len(sel)]
    t3, sea = [], []
    ci = I.CHANNELS.index('reloc_pow')
    for i in sel:
        ec = I.EasyClip(clips[i])
        idx = [4, 9, 14]
        z1, z2 = ec.frames(idx, a.device)
        x, info = I.classical_products(z1, z2, ec.geometry(idx, a.device))
        rp = x[:, ci].cpu().numpy()
        blobs, big = [], []
        for t in range(len(idx)):
            m = ndi.binary_closing(rp[t] > 1.0, iterations=2)                 # relocated power > 10 x sea level
            lbl, nl = ndi.label(m)
            ar = ndi.sum(m, lbl, np.arange(1, nl + 1)) if nl else np.zeros(0)
            blobs.append(int((ar >= 30).sum()))
            big.append(int((ar >= 300).sum()))
        t3.append(dict(clip=clips[i].name, split=clips[i].parent.parent.name, n_ships=int(facts[i]['n']), blobs_ge30px=float(np.mean(blobs)),
                       blobs_ge300px=float(np.mean(big)), reloc_max=float(rp.max()), gated_px_per_frame=info['gated_pixels'] / len(idx), sea_db=info['sea_db']))
        sea.append((facts[i]['n'], info['sea_db']))
        del x, z1, z2
    e_ = [r for r in t3 if r['n_ships'] == 0]
    s_ = [r for r in t3 if r['n_ships'] > 0]
    rep['T3'] = dict(rows=t3, empty=dict(clips=len(e_), blobs_ge30=float(np.mean([r['blobs_ge30px'] for r in e_])) if e_ else None,
                                         blobs_ge300=float(np.mean([r['blobs_ge300px'] for r in e_])) if e_ else None,
                                         reloc_max=float(np.max([r['reloc_max'] for r in e_])) if e_ else None),
                     ships=dict(clips=len(s_), blobs_ge30=float(np.mean([r['blobs_ge30px'] for r in s_])) if s_ else None,
                                blobs_ge300=float(np.mean([r['blobs_ge300px'] for r in s_])) if s_ else None,
                                blobs_ge300_per_ship=float(np.mean([r['blobs_ge300px'] / r['n_ships'] for r in s_])) if s_ else None))
    if not a.meta_only:
      print('T3 relocated power blobs per frame (> 10 x sea level): empty clips (%d): >= 30 px %s, >= 300 px %s, max value %s | ship clips (%d): >= 30 px %s, >= 300 px %s (%s per ship)'
          % (len(e_), rep['T3']['empty']['blobs_ge30'], rep['T3']['empty']['blobs_ge300'], rep['T3']['empty']['reloc_max'], len(s_),
             rep['T3']['ships']['blobs_ge30'], rep['T3']['ships']['blobs_ge300'], rep['T3']['ships']['blobs_ge300_per_ship']))

    # ---------------- T4 metadata-only probe, T6 layout
    feats, names = [], None
    for c in clips:
        m = json.loads((c / 'sar/sar_meta.json').read_text())
        d = {k: float(v) for k, v in leaves(m) if isinstance(v, (int, float)) and not isinstance(v, bool)}
        for k, v in leaves(m):
            if isinstance(v, str) and k.split('/')[-1] in ('pol', 'side'):
                d[k] = float(v in ('VV', 'R'))
        feats.append(d)
    common = sorted(set.intersection(*[set(d) for d in feats]))
    X = np.array([[d[k] for k in common] for d in feats])
    keep = X.std(0) > 0
    X = X[:, keep]
    rep['T4'] = dict(n_features=int(X.shape[1]), n_clips=len(clips))
    if len(clips) >= 30 and nship.std() > 0:
        r2_n, _ = ridge_cv(X, nship.astype(float))
        r2_nk, _ = knn_cv(X, nship.astype(float))
        has = (nship > 0).astype(float)
        _, p = ridge_cv(X, has)
        acc = float(np.mean((p > 0.5) == (has > 0.5)))
        base = float(max(has.mean(), 1 - has.mean()))
        w = [i for i in range(len(clips)) if facts[i]['n'] > 0]
        P = np.array([facts[i]['pos'].mean(0) for i in w])
        r2_e, _ = ridge_cv(X[w], P[:, 0])
        r2_nn, _ = ridge_cv(X[w], P[:, 1])
        r2_ek, _ = knn_cv(X[w], P[:, 0])
        r2_nk2, _ = knn_cv(X[w], P[:, 1])
        # shuffled-target reference: the spread of cross-validated R^2 when there is no relation at all
        rng = np.random.default_rng(1)
        ref = [ridge_cv(X, rng.permutation(nship.astype(float)), seed=s)[0] for s in range(20)]
        rep['T4'].update(r2_ship_count_ridge=r2_n, r2_ship_count_knn=r2_nk, has_ship_accuracy=acc, majority_baseline=base,
                         r2_position_east_ridge=r2_e, r2_position_north_ridge=r2_nn, r2_position_east_knn=r2_ek, r2_position_north_knn=r2_nk2,
                         r2_shuffled_reference_mean=float(np.mean(ref)), r2_shuffled_reference_p95=float(np.quantile(ref, 0.95)))
        print('T4 metadata-only probe (%d numeric features, %d clips, 5-fold): ship count R2 ridge %.3f / kNN %.3f (shuffled-target reference mean %.3f, p95 %.3f); '
              'has-ship accuracy %.3f vs majority %.3f; mean ship position R2 east %.3f / north %.3f (ridge), %.3f / %.3f (kNN)'
              % (X.shape[1], len(clips), r2_n, r2_nk, np.mean(ref), np.quantile(ref, 0.95), acc, base, r2_e, r2_nn, r2_ek, r2_nk2))
    else:
        print('T4 skipped: needs >= 30 clips with varying ship count (have %d)' % len(clips))
    allpos, rel, vl = [], [], []
    for c, f in zip(clips, facts):
        if f['n'] == 0:
            continue
        m = json.loads((c / 'sar/sar_meta.json').read_text())
        aim = np.array(m['geometry']['aimpoint_enu_m'][:2])
        fr = m['frames'][m['n_frames'] // 2]
        u, av = np.array(fr['ground_look_en']), np.array(fr['iso_range_en'])
        tr = json.loads((c / 'truth/truth.json').read_text())
        for p, t in zip(f['pos'], tr['ships']):
            d = p - aim
            allpos.append(d)
            rel.append([d @ u, d @ av])
            vl.append(t['frames'][m['n_frames'] // 2]['v_los_mps'])
    if allpos:
        allpos, rel, vl = np.array(allpos), np.array(rel), np.array(vl)
        half = 750.0
        r = np.linalg.norm(allpos, axis=1)
        rep['T6'] = dict(n_ships=len(allpos), mean_e=float(allpos[:, 0].mean()), mean_n=float(allpos[:, 1].mean()), std_e=float(allpos[:, 0].std()),
                         std_n=float(allpos[:, 1].std()), uniform_std_reference=float(2 * (half - 30) / math.sqrt(12)),
                         frac_within_100m_of_centre=float(np.mean(r < 100)), uniform_frac_within_100m=float(math.pi * 100 ** 2 / (2 * half) ** 2),
                         frac_per_quadrant=[float(np.mean((allpos[:, 0] > 0) == a_ and (allpos[:, 1] > 0) == b_) if False else np.mean(((allpos[:, 0] > 0) == a_) & ((allpos[:, 1] > 0) == b_))) for a_ in (True, False) for b_ in (True, False)],
                         corr_iso_range_position_vs_v_los=float(np.corrcoef(rel[:, 1], vl)[0, 1]) if len(vl) > 2 else None,
                         corr_range_position_vs_v_los=float(np.corrcoef(rel[:, 0], vl)[0, 1]) if len(vl) > 2 else None)
        print('T6 true positions relative to the aim point (%d ships): mean (%.0f, %.0f) m, std (%.0f, %.0f) m (uniform over the usable square: %.0f); within 100 m of the centre %.3f (uniform %.3f); '
              'quadrants %s; corr(position along iso-range, v_los) %.2f; corr(position along range, v_los) %.2f'
              % (len(allpos), rep['T6']['mean_e'], rep['T6']['mean_n'], rep['T6']['std_e'], rep['T6']['std_n'], rep['T6']['uniform_std_reference'],
                 rep['T6']['frac_within_100m_of_centre'], rep['T6']['uniform_frac_within_100m'], [round(x, 2) for x in rep['T6']['frac_per_quadrant']],
                 rep['T6']['corr_iso_range_position_vs_v_los'] or 0, rep['T6']['corr_range_position_vs_v_los'] or 0))

    # ---------------- T5 label shuffle with the classical baseline
    try:
        import baseline as BL
        import evalv2 as EV
        w = [] if a.meta_only else [i for i in range(len(clips)) if facts[i]['n'] > 0][:8]
        if len(w) >= 2:
            dets = {i: BL.detect_clip(clips[i], 'dpca', a.device) for i in w}
            for i in w:
                dets[i] = (dets[i] + [[] for _ in range(19)])[:19]
            own = EV.summarise({clips[i].name: EV.evaluate_clip(clips[i], dets[i], track=False) for i in w})
            sh = EV.summarise({clips[i].name: EV.evaluate_clip(clips[w[(j + 1) % len(w)]], dets[i], track=False) for j, i in enumerate(w)})
            # chance: probability that a uniformly placed point is within the hit radius of a ship
            rep['T5'] = dict(clips=len(w), own_labels=dict(centre_hit=own['all']['centre_hit'], matched=own['all']['matched'], place_med=own['all']['place_med_m']),
                             shuffled_labels=dict(centre_hit=sh['all']['centre_hit'], matched=sh['all']['matched'], place_med=sh['all']['place_med_m']))
            print('T5 baseline scored against its own labels: centre hit %.2f, placement median %s m | against ANOTHER clip\'s labels: centre hit %.3f, matched within 150 m %.2f, placement median %s m'
                  % (own['all']['centre_hit'], own['all']['place_med_m'], sh['all']['centre_hit'], sh['all']['matched'], sh['all']['place_med_m']))
    except Exception as e:  # noqa: BLE001
        print('T5 failed:', repr(e))

    # ---------------- T7 other checks
    src = (Path(__file__).resolve().parent / 'inputs.py').read_text(encoding='utf-8')
    code = '\n'.join(l for l in src.split('"""')[2:] if True) if src.count('"""') >= 2 else src
    opens = [l.strip() for l in src.splitlines() if ('open(' in l or 'read_text' in l or 'np.load' in l or 'json.load' in l)]
    refs = [w_ for w_ in ("'labels'", "'truth'", 'labels/', 'truth/', 'labels.json', 'truth.json', 'ships.json', 'scenario.json', 'tracks.csv') if w_ in code.replace('labels/ or truth/', '')]
    by = np.array([sum(p.stat().st_size for p in (c / 'sar').iterdir()) for c in clips], float)
    rep['T7'] = dict(file_reads_in_inputs_py=opens, forbidden_path_strings_in_inputs_py=refs, sar_folder_bytes_distinct=sorted(set(int(b) // 1000000 for b in by)),
                     corr_sar_bytes_vs_ship_count=float(np.corrcoef(by, nship)[0, 1]) if by.std() > 0 and nship.std() > 0 else 0.0,
                     sea_level_db_by_ship_count={str(k): float(np.mean([s for n_, s in sea if n_ == k])) for k in sorted({n_ for n_, _ in sea})})
    print('T7 inputs.py file reads: %s | forbidden path strings in its code: %s | corr(sar bytes, ship count) %.3f | image sea level (dB) by ship count %s'
          % (opens, refs or 'none', rep['T7']['corr_sar_bytes_vs_ship_count'], {k: round(v, 2) for k, v in rep['T7']['sea_level_db_by_ship_count'].items()}))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, default=float))


if __name__ == '__main__':
    main()
