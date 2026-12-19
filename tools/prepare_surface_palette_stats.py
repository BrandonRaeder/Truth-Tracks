"""Reproducible linear-color means for imagery-conditioned scan microtexture."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    source=json.loads((ROOT/'data/assets/surfaces/provenance.json').read_text());stats={}
    for role,spec in source['materials'].items():
        file=ROOT/spec['files']['color']['path'];digest=hashlib.sha256(file.read_bytes()).hexdigest()
        assert digest==spec['files']['color']['sha256']
        rgb=np.asarray(Image.open(file).convert('RGB'),dtype=np.float32)/255
        linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
        stats[role]={'sha256':digest,'mean_linear_rgb':linear.mean(axis=(0,1),dtype=np.float64).tolist()}
    (ROOT/'data/assets/surfaces/palette_stats.json').write_text(json.dumps({'method':'Mean of sRGB-decoded source diffuse pixels; appearance normalization, not measured albedo.','materials':stats},indent=2))
