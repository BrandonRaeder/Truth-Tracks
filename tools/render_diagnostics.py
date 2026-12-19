"""Detect saturated engine warning text that is sometimes absent from logs."""
from PIL import Image
import numpy as np
from collections import Counter
import re

def material_warnings(text):
    """Return evidence of a missing shader or a rendered default substitution."""
    return [line for line in text.splitlines() if any(message in line for message in
        ('Default Material will be used','missing usage flag','Failed to compile Material'))]


def stable_sampling_audit(text,output_frames,samples,repeats=1):
    records=[tuple(map(int,row)) for row in re.findall(r'TRUTHTRACKS_RENDER_SAMPLING frame=(-?\d+) sample=(\d+) shading_index=(\d+) output_index=(\d+)',text)]
    # MRQ can construct a final view just past the exported range. It produces
    # no output image and is also excluded by image_samples.csv's existing gate.
    rows=[r for r in records if 0<=r[0]<output_frames]
    expected=Counter({(f,s):repeats for f in range(output_frames) for s in range(samples)})
    passed=Counter((f,s) for f,s,_,_ in rows)==expected and all(s==i and f==o for f,s,i,o in rows)
    return dict(passed=passed,output_samples=len(rows),non_output_view_calls=len(records)-len(rows),
        scope='Actual final view-family shader and output indices for exported samples')


def overlay_warnings(path):
    with Image.open(path) as im:a=np.asarray(im.convert('RGB'))[80:170,340:]
    if not a.size:return []
    red=(a[:,:,0]>180)&(a[:,:,1]<85)&(a[:,:,2]<85)
    yellow=(a[:,:,0]>245)&(a[:,:,1]>245)&(a[:,:,2]<20)
    return [name for name,mask,threshold in [('red engine diagnostic',red,220),('yellow engine diagnostic',yellow,60)]
            if int(mask.sum(axis=1).max())>threshold and int(mask.sum())>220]
