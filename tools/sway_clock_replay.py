"""Validate actual tree-material readbacks and replay clocks at shutter times."""
import math,re

def validate(text,runs,fixed_clock_s,expected_pine_materials):
    clocks=re.findall(r'TRUTHTRACKS_SHRUB_SAMPLE frame=(\d+) sample=(\d+) current=([\d.]+) previous=([\d.]+)',text)
    materials=re.findall(r'TRUTHTRACKS_SWAY_MATERIAL_SAMPLE frame=(\d+) sample=(\d+) materials=(\d+) pine=(\d+) current_error=([\d.]+) previous_error=([\d.]+) strength_error=([\d.]+) missing=(\d+)',text)
    count=sum(map(len,runs));assert count>0 and len(clocks)==len(materials)==count,'Missing or duplicate clock/material samples'
    index=0;maximum=0.;readback_maximum=0.
    for samples in runs:
        last=0.
        for sample in samples:
            frame,temporal,current,previous=clocks[index];mf,mt,total,pine,ce,pe,se,missing=materials[index];index+=1
            key=(int(sample['frame']),int(sample['temporal_sample']));assert key==(int(frame),int(temporal))==(int(mf),int(mt))
            expected=float(sample['time_s']) if fixed_clock_s is None else float(fixed_clock_s)
            expected_previous=last if fixed_clock_s is None else expected
            values=[float(current),float(previous),float(ce),float(pe),float(se)];assert all(map(math.isfinite,values))
            maximum=max(maximum,abs(float(current)-expected),abs(float(previous)-expected_previous));last=float(current)
            assert int(total)>0 and int(pine)==expected_pine_materials and int(missing)==0
            readback_maximum=max(readback_maximum,*map(float,[ce,pe,se]))
    assert maximum<1e-8 and readback_maximum<1e-5,(maximum,readback_maximum)
    return dict(passed=True,samples=count,runs=len(runs),maximum_clock_error_s=maximum,maximum_material_parameter_error=readback_maximum,
                pine_materials_per_sample=expected_pine_materials,scope='Submitted material scalar readbacks and replay times; visible RGB motion tested separately, not GPU vertex/optical-flow ground truth.')
