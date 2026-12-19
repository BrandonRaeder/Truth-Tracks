"""Original MIT. Shared bounded optical tree sway, metres and explicit seconds.

Artistic small breeze only, not branch mechanics or a wind-speed calibration.
Current and previous clocks are supplied by the existing native shrub clock.
"""
import math

MODEL='height_squared_two_sine_v1'
INPUTS=['World','Seed','Height','Anchor','Clock','Strength']
# cm in the material; .7+.3=1 and the rounded direction length is below1.
CODE='float w=saturate((World.z-Anchor)/max(1.,Height)); float phase=Seed*6.28318530718; float sway=.7*sin(Clock*1.2+phase)+.3*sin(Clock*2.9+phase*1.71); float a=min(12.,max(0.,Height)*.008)*w*w*sway*saturate(Strength); return float3(a*.9284766,a*.3713906,0);'
DIRECTION=(.9284766,.3713906)


def tip_bound_m(height_m):
    if not math.isfinite(height_m) or not 0<height_m<=100:raise ValueError('Invalid tree height')
    return min(.12,.008*height_m)


def offset_m(z_m,anchor_m,height_m,seed,clock_s,strength=1.):
    bound=tip_bound_m(height_m)
    if not all(math.isfinite(x) for x in (z_m,anchor_m,seed,clock_s,strength)):raise ValueError('Nonfinite sway input')
    weight=min(1.,max(0.,(z_m-anchor_m)/max(.01,height_m)))
    phase=seed*2*math.pi;sway=.7*math.sin(clock_s*1.2+phase)+.3*math.sin(clock_s*2.9+phase*1.71)
    a=bound*weight*weight*sway*min(1.,max(0.,strength))
    return (a*DIRECTION[0],a*DIRECTION[1],0.)


def expand_radially(slabs,height_m):
    """Return new slabs: original source padding remains, separate wind added."""
    extra=tip_bound_m(height_m)
    return [[low,high,radius+extra] for low,high,radius in slabs]
