"""MIT. Learned refiner for tools/imagery_deghost_v1.py: OWLv2 open-vocabulary detection on imagery tiles.

Runs in the separate ML venv ($TT_WORK_ROOT\\venv_deghost_ml: CPU torch + transformers; the project venv stays
untouched) as a subprocess of imagery_deghost_v1.py:

    <ml python> tools/deghost_owlv2_v1.py <image> <out.json> --gsd G [--scales large,small] [--device cpu|cuda]

Weights: google/owlv2-base-patch16-ensemble (Apache-2.0; CLIP backbone pre-trained on public image-caption data,
detection fine-tuned on public detection data such as COCO / OpenImages per the model card; no DOTA / xView / iSAID /
other research-only aerial sets). See docs/IMAGERY_DEGHOST_V1.md (licences) for the full record.

Two passes, each on overlapping 960 px tiles resampled to a fixed ground spacing so object pixel sizes are the same at
any source GSD: 'large' (aircraft / ships at 0.5 m / px, 480 m tiles) and 'small' (cars, trucks, buses, boats, rail
cars at 0.15 m / px, 144 m tiles; skipped when the source is coarser than 1 m; coarse collars run the large pass at
<= 2x upsampling, nothing runs on imagery coarser than 4 m). Boxes are returned in source pixels,
class-agnostic NMS per pass. Nothing location-specific.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
MODEL = 'google/owlv2-base-patch16-ensemble'
PASSES = {
    'large': dict(spacing=0.5, prompts=['a satellite photo of an airplane', 'a satellite photo of a ship',
                                        'a satellite photo of a boat', 'a satellite photo of a train',
                                        'a satellite photo of a parking lot full of cars']),
    'small': dict(spacing=0.15, prompts=['a satellite photo of a car', 'a satellite photo of a truck',
                                         'a satellite photo of a bus', 'a satellite photo of a boat',
                                         'a satellite photo of a train car', 'a satellite photo of a van']),
}
LABEL = {'airplane': 'aircraft', 'ship': 'ship', 'boat': 'boat', 'train': 'train', 'car': 'car', 'truck': 'van_truck_bus',
         'bus': 'van_truck_bus', 'train car': 'train', 'van': 'van_truck_bus', 'parking lot full of cars': 'vehicle_lot'}
TILE = 960


def nms(boxes, scores, thr=.5):
    order = np.argsort(-scores); keep = []
    while len(order):
        i = order[0]; keep.append(i)
        if len(order) == 1:
            break
        b = boxes[order[1:]]
        xx1 = np.maximum(boxes[i, 0], b[:, 0]); yy1 = np.maximum(boxes[i, 1], b[:, 1])
        xx2 = np.minimum(boxes[i, 2], b[:, 2]); yy2 = np.minimum(boxes[i, 3], b[:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        order = order[1:][inter / np.maximum(a + ab - inter, 1e-6) < thr]
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('image'); ap.add_argument('out'); ap.add_argument('--gsd', type=float, required=True)
    ap.add_argument('--scales', default='large,small'); ap.add_argument('--device', default='cpu')
    ap.add_argument('--threshold', type=float, default=.08); ap.add_argument('--max-tiles', type=int, default=0)
    a = ap.parse_args()
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    torch.set_num_threads(max(1, (torch.get_num_threads())))
    proc = Owlv2Processor.from_pretrained(MODEL); model = Owlv2ForObjectDetection.from_pretrained(MODEL).to(a.device).eval()
    src = Image.open(a.image).convert('RGB'); W, H = src.size
    out = dict(model=MODEL, gsd=a.gsd, size=[W, H], passes={})
    t0 = time.time()
    for name in a.scales.split(','):
        P = PASSES[name]
        if (name == 'small' and a.gsd > 1.0) or a.gsd > 4.0:
            continue
        spacing = max(P['spacing'], .5 * a.gsd) if name == 'large' else P['spacing']   # coarse collars: upsample <= 2x
        f = a.gsd / spacing                           # source px -> tile px
        img = src.resize((max(1, round(W * f)), max(1, round(H * f))), Image.BICUBIC) if abs(f - 1) > .02 else src
        IW, IH = img.size
        step = int(TILE * .75)
        xs = list(range(0, max(1, IW - TILE) + 1, step)) + ([IW - TILE] if IW > TILE and (IW - TILE) % step else [])
        ys = list(range(0, max(1, IH - TILE) + 1, step)) + ([IH - TILE] if IH > TILE and (IH - TILE) % step else [])
        texts = [P['prompts']]
        with torch.no_grad():
            tf = proc(text=texts, return_tensors='pt')
            tf = {k: v.to(a.device) for k, v in tf.items()}
        boxes, scores, labels = [], [], []
        n = 0

        def prepared(x0, y0):  # CPU part of a tile (crop, blank test, processor), done ahead while the GPU runs
            tile = img.crop((x0, y0, x0 + TILE, y0 + TILE))
            if np.asarray(tile).std() < 3:             # blank (outside imagery)
                return None
            return proc(images=tile, return_tensors='pt')['pixel_values']
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(4); order = [(x0, y0) for y0 in ys for x0 in xs]; ahead = {}
        for i in range(min(8, len(order))):
            ahead[i] = pool.submit(prepared, *order[i])
        for i, (x0, y0) in enumerate(order):
            if i + 8 < len(order):
                ahead[i + 8] = pool.submit(prepared, *order[i + 8])
            if True:
                pv = ahead.pop(i).result()
                if pv is None:
                    continue
                with torch.no_grad():
                    pv = pv.to(a.device)
                    o = model(pixel_values=pv, **tf)
                logits = o.logits[0].sigmoid().cpu().numpy()          # (patches, prompts)
                bx = o.pred_boxes[0].cpu().numpy()                     # cx, cy, w, h normalised to the padded square
                best = logits.max(1); lab = logits.argmax(1)
                sel = best >= a.threshold
                for (cx, cy, w, h), s, l in zip(bx[sel], best[sel], lab[sel]):
                    S = TILE   # tile is square, no padding
                    x1, y1, x2, y2 = (cx - w / 2) * S + x0, (cy - h / 2) * S + y0, (cx + w / 2) * S + x0, (cy + h / 2) * S + y0
                    # drop boxes touching an inner tile edge (the overlapping neighbour sees them whole)
                    m = 4
                    if (x1 - x0 < m and x0 > 0) or (y1 - y0 < m and y0 > 0) or (x0 + S - x2 < m and x0 + S < IW) or (y0 + S - y2 < m and y0 + S < IH):
                        continue
                    boxes.append([x1 / f, y1 / f, x2 / f, y2 / f]); scores.append(float(s))
                    labels.append(LABEL[P['prompts'][l].replace('a satellite photo of an ', '').replace('a satellite photo of a ', '')])
                n += 1
                if a.max_tiles and n >= a.max_tiles:
                    break
        pool.shutdown(wait=False, cancel_futures=True)
        B = np.asarray(boxes, float).reshape(-1, 4); Sc = np.asarray(scores, float)
        keep = nms(B, Sc) if len(B) else []
        out['passes'][name] = dict(spacing_m=spacing, tiles=n, prompts=P['prompts'],
                                   detections=[dict(box=[round(v, 1) for v in B[i]], score=round(float(Sc[i]), 4), cls=labels[i]) for i in keep])
        print(json.dumps({'pass': name, 'tiles': n, 'detections': len(keep), 'seconds': round(time.time() - t0, 1)}), flush=True)
    out['seconds'] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out), encoding='utf-8')


if __name__ == '__main__':
    main()
