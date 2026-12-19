"""MIT. Colour calibration of understory v2 foliage textures to appearance priors (forest floor v3).

    .venv/Scripts/python.exe tools/understory_calibration_v1.py      -> data/assets/understory_v2_calibration.json

Per material: the texture's own mean linear colour over its foliage pixels (alpha > 0.5; needles: green-dominant
pixels) is measured, partly desaturated (keeping `hue_keep` of its chroma) and scaled per channel so its mean lands
on the prior. tools/import_understory_v2.py applies it as Desaturation(fraction) x Constant3Vector(factor) on the base
colour and sets the two-sided-foliage transmission (subsurface = diffuse x sss).
Priors (linear albedo; literature ranges, not measurements):
  conifer needles   R/G 0.70, B/G 0.28 at 0.85 x the texture's own luminance (the Poly Haven pine sapling reads
                    yellow-green, R/G 0.87, B/G 0.41, next to the fir saplings' 0.69 / 0.25); its needle cards are 89 %
                    opaque (fir 23 %), so backlit transmission dominates: 0.08; needle luminance capped at 0.08 (conifer needles reflect ~4-8 % of visible light; the
                    pine_tree_01 needles of the open-pine pack: R/G 0.88, B/G 0.43 at luminance 0.22, the bright
                    yellow-green conifer seen in boreal stands; applied in place by tools/calibrate_foliage_v1.py with
                    its transmission scaled x 0.5)
  moss cushions     0.090 / 0.107 / 0.044 (mean of the forest floor v1 cold / humid moss priors); transmission 0.25
  lichen mats       0.30 / 0.31 / 0.24 (pale grey-green Cladonia mats, visible reflectance ~0.3-0.4); transmission 0.15
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PH = ROOT / 'data/assets/polyhaven'
LW = np.array([.2126, .7152, .0722])
SPECS = {
    # material name: (texture prefix dir, diff, alpha, pixel rule, target, hue_keep, sss)
    'pine_sapling_small_twig': ('pine_sapling_small', 'pine_sapling_small_twig_diff_2k.png', 'pine_sapling_small_twig_alpha_2k.png', 'needle', 'ratio', 1., .08),
    'pine_tree_01_twig': ('pine_tree_01', 'pine_tree_01_twig_diff_2k.png', 'pine_tree_01_twig_alpha_2k.png', 'needle', 'ratio', 1., .5),
    'fir_sapling_medium_twigs': ('fir_sapling_medium', 'fir_sapling_medium_twigs_diff_2k.png', 'fir_sapling_medium_twigs_diff_2k.png', 'needle', 'ratio', 1., .5),
    'moss_01': ('moss_01', 'moss_01_diff_2k.jpg', 'moss_01_alpha_2k.png', 'alpha', (.090, .107, .044), .35, .25),
    'lichen_01': ('moss_01', 'moss_01_diff_2k.jpg', 'moss_01_alpha_2k.png', 'alpha', (.30, .31, .24), .15, .15),
}


# materials calibrated in place (tools/calibrate_foliage_v1.py); the others are calibrated at import (import_understory_v2.py)
UE_MATERIALS = {'pine_tree_01_twig': ['/Game/Vegetation/Pines/Materials/M_OpenPineNeedles'],
                'fir_sapling_medium_twigs': ['/Game/Vegetation/Materials/M_fir_sapling_medium_twigs']}   # understory / shrub young firs (SM_FirYoung*)


def lin(path):
    x = np.asarray(Image.open(path).convert('RGB')).astype(np.float64) / 255.
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def main():
    out = {}
    for name, (d, diff, alpha, rule, target, keep, sss) in SPECS.items():
        c = lin(PH / d / 'textures' / diff)
        a = np.asarray(Image.open(PH / d / 'textures' / alpha).convert('LA' if alpha == diff else 'L')).astype(np.float64) / 255.
        a = a[..., -1] if a.ndim == 3 else a          # RGBA diffuse: its own alpha
        m = a > .5
        if rule == 'needle':
            m &= c[..., 1] > c[..., 0] * 1.02
        mean = c[m].mean(0); L = float(mean @ LW)
        # UE Desaturation(fraction f): lerp(colour, luminance, f); keep = 1 - f
        des = mean + (1 - keep) * (L - mean)
        if target == 'ratio':     # needles: R/G 0.70, B/G 0.28 at the texture's own luminance
            t = np.array([.70, 1., .28]); t *= min(.85 * L, .08) / float(t @ LW)
        else:
            t = np.array(target)
        f = t / np.maximum(des, 1e-5)
        ue = UE_MATERIALS.get(name)
        out[name] = dict(ue_materials=ue, source=f'{d}/textures/{diff}', pixels=int(m.sum()), mean_linear=[round(float(v), 4) for v in mean],
                         target_linear=[round(float(v), 4) for v in t], desaturation=round(1 - keep, 3), factor=[round(float(v), 4) for v in f], sss=sss)
    p = ROOT / 'data/assets/understory_v2_calibration.json'
    p.write_text(json.dumps(dict(generator='tools/understory_calibration_v1.py', materials=out), indent=1), encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
