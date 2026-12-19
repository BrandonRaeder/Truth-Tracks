"""MIT. G4 noise floor of the real Umbra-07 Port of LA image, from the calibrated 8x8-look sigma0 map of g4_umbra_map.py.

A thermal noise floor is additive and the same everywhere, so local means of sigma0 can never go below it: the script prints the
low percentiles and the minimum of 9x9-block local means (5,184 looks, speckle +-0.06 dB) over the image interior, the same for
boxes of open and sheltered water, and the normalised spread of single block values on water (pure 64-look speckle = 0.125).
Result of 12 Nov: minimum -13.1 dB, 1st percentile -12.8 dB, open water median -12.5 dB with spread 0.135: a floor at about
-12.8 dB that the water itself sits under. Read-only."""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import numpy as np
from scipy import ndimage as ndi
s0=np.load(str(WORK_ROOT / 'Runs/mesh_v1/g4/sigma0_lk8.npy')).astype(np.float64)
print(s0.shape)
db=lambda x:10*np.log10(np.maximum(x,1e-12))
# interior only (borders are tapered)
I=s0[250:2150, 400:5100]
mean33=ndi.uniform_filter(I,9)            # 9x9 blocks of 8x8 looks = 5184 looks: speckle +-0.06 dB
m=db(mean33)
print('interior local-mean (9x9 blocks) percentiles dB:')
for p in (0.001,0.01,0.1,1,5,20,50,80): print('  p%-6s %.2f'%(p,np.percentile(m,p)))
print('min',m.min())
# boxes (rows, cols in lk8 blocks of the full map)
boxes=dict(outer_harbour_open=(650,1000,3700,4700), far_right_water=(300,900,4900,5300), inner_channel_top=(230,330,2650,3150),
           basin_mid=(700,1150,2300,2700), left_channel=(900,1200,1150,1350))
for k,(r0,r1,c0,c1) in boxes.items():
    b=s0[r0:r1,c0:c1]; lm=db(ndi.uniform_filter(b,9))
    print('%-22s mean %.2f dB  median %.2f  local-mean p1 %.2f p50 %.2f p99 %.2f   norm.std of block values %.3f (pure 64-look speckle = 0.125)'%(k,db(b.mean()),db(np.median(b)),np.percentile(lm,1),np.percentile(lm,50),np.percentile(lm,99),np.std(b[b<np.percentile(b,95)])/np.mean(b[b<np.percentile(b,95)])))
# where are the darkest 0.01% of local means? 
thr=np.percentile(m,0.05); rr,cc=np.nonzero(m<thr)
print('darkest 0.05%% local means < %.2f dB; rows %d-%d cols %d-%d (interior coords +250,+400)'%(thr,rr.min()+250,rr.max()+250,cc.min()+400,cc.max()+400))
h,e=np.histogram(m,bins=np.arange(-20,-5,0.25)); 
for a,b in zip(e[:-1],h): 
    if b: print('%.2f %d'%(a,b))
