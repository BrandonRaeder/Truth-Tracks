"""CPU diagnostic reference for the original optical ocean appearance.

This is used for batch coverage/phase/filter diagnostics, not native rendering
or physical ship forces. FFT fields are sampled with the same periodic bilinear
grid convention; the native shader and real material still need visual review.
"""
import numpy as np

AGES=(0.,.65,1.8,4.)
WEIGHTS=(.55,.42,.25,.10)


def smooth(a,b,x):
    t=np.clip((np.asarray(x)-a)/(b-a),0.,1.)
    return t*t*(3.-2.*t)


def hash_cells(cell):
    cell=np.asarray(cell)
    p=np.stack((cell[...,0],cell[...,1],cell[...,0]),axis=-1)*(.1031,.1030,.0973)
    p=np.mod(p,1.)
    p+=np.sum(p*(p[...,[1,2,0]]+33.33),axis=-1)[...,None]
    return np.mod((p[...,0]+p[...,1])*p[...,2],1.)


def noise(points):
    p=np.asarray(points);cell=np.floor(p);f=p-cell;f=f*f*f*(f*(f*6.-15.)+10.)
    return ((1-f[...,1])*((1-f[...,0])*hash_cells(cell)+f[...,0]*hash_cells(cell+(1,0)))+
            f[...,1]*((1-f[...,0])*hash_cells(cell+(0,1))+f[...,0]*hash_cells(cell+1)))


def phase_speed(period,grid,wind,fetch):
    g=9.80665
    omega=max(22.*(g*g/max(wind*max(fetch,100.),.25))**(1/3),.13*2*np.pi*g/max(wind,.25))
    k=np.clip(omega*omega/g,2*np.pi*3/period,2*np.pi*max(grid/6,4)/period)
    return np.sqrt(g/k)


def foam_birth(field,hs,threshold,wind):
    field=np.asarray(field)
    crest=smooth(.2,1.35,field[...,0]/max(hs*.25,.02))
    steep=np.sqrt(np.maximum(0.,np.sum(field[...,1:3]**2,axis=-1)+.35*field[...,3]))
    onset=max(threshold,.025)
    return crest*smooth(onset,1.6*onset,steep)*smooth(3.,12.,wind)


def breakup(points,downwind,footprint):
    p=np.asarray(points);across=np.array((-downwind[1],downwind[0]))
    streak=np.stack((p@downwind*.035,p@across*.14),axis=-1)
    broad=noise(streak+(7.13,21.71));medium=noise(p*.193+(41.3,17.1));fine=noise(p*1.331+(-9.7,5.31))
    fine=.5+(fine-.5)*np.exp(-np.asarray(footprint)**2*.9)
    medium=.5+(medium-.5)*np.exp(-np.asarray(footprint)**2*.018)
    return .35+1.2*smooth(.21,.77,.48*broad+.32*medium+.20*fine)


def bubble_film(points,footprint):
    q=np.asarray(points)/.012;cell=np.floor(q);f=q-cell
    nearest=np.full(q.shape[:-1],1e6);radius=np.full(q.shape[:-1],.3)
    for y in (-1,0,1):
        for x in (-1,0,1):
            n=np.array((x,y));c=cell+n
            centre=.15+.70*np.stack((hash_cells(c+(19.7,41.1)),hash_cells(c+(-37.9,7.3))),axis=-1)
            distance=np.linalg.norm(n+centre-f,axis=-1);replace=distance<nearest
            nearest=np.minimum(nearest,distance);radius=np.where(replace,.19+.20*hash_cells(c+(5.7,-27.3)),radius)
    # Conservative isotropic footprint proxy for the diagnostic, not GPU quad
    # derivatives. The far-film mean and bounded close detail are exact limits.
    width=np.maximum(np.asarray(footprint)/.012,.035)
    rim=1.-smooth(.045,.045+width,np.abs(nearest-radius))
    return .67+(.43+.57*rim-.67)*np.exp(-(np.asarray(footprint)/.012)**2*.75)


def sample_grid(field,period,points):
    p=np.asarray(points);n=field.shape[0];q=np.mod(p/period*n,n);indices=np.floor(q).astype(int)
    fx=q[...,0]-indices[...,0];fy=q[...,1]-indices[...,1];x=indices[...,0];y=indices[...,1]
    return ((1-fy)[...,None]*((1-fx)[...,None]*field[y,x]+fx[...,None]*field[y,(x+1)%n])+
            fy[...,None]*((1-fx)[...,None]*field[(y+1)%n,x]+fx[...,None]*field[(y+1)%n,(x+1)%n]))


def intrinsic_variance(mips,uv,lod):
    """Interpolate per-node variance; base interpolation adds no phantom power."""
    points=np.asarray(uv);level=float(np.clip(lod,0,len(mips)-1))
    if not np.isfinite(level) or points.shape[-1:]!=(2,) or not np.isfinite(points).all():raise ValueError('Variance sampling input')
    def at(index):
        if index==0:return np.zeros(points.shape[:-1])
        field=np.asarray(mips[index]);variance=np.maximum(0.,field[...,3]-np.sum(field[...,1:3]**2,axis=-1))
        return sample_grid(variance[...,None],1.,points-.5/len(field))[...,0]
    lower=int(np.floor(level));upper=min(lower+1,len(mips)-1);weight=level-lower
    a=at(lower)
    return a if lower==upper or weight==0 else (1-weight)*a+weight*at(upper)


def micro_filter(phase_footprint):
    p=np.asarray(phase_footprint)
    if p.shape[-1:]!=(2,) or not np.isfinite(p).all():raise ValueError('Ripple footprint')
    axis=np.max(np.abs(p),axis=-1)
    return np.exp(-np.sum(p*p,axis=-1)/24.)*(1.-smooth(.5*np.pi,np.pi,axis))


def micro_direction_bank(wind_from=270.):
    """Eight power bands, four irregular forward wind-spread modes each."""
    index=np.arange(1,33).reshape(8,4)
    u=np.mod(index*.7548776662466927+.13,1.)
    v=np.mod(index*.5698402909980532+.37,1.)
    angle=np.deg2rad(270.-wind_from)+1.25*(2*u-1.)
    directions=np.stack((np.cos(angle),np.sin(angle)),axis=-1)
    return directions,2*np.pi*v


def foam_coverage(fields,lengths,points,time,*,wind=5.,fetch=20000.,wind_from=270.,hs=.5,
                  threshold=.22,strength=1.,fade=1.,footprint=.1):
    """Pure evaluation: call order/replay and skipped frames cannot change it."""
    p=np.asarray(points);angle=np.deg2rad(270.-wind_from);downwind=np.array((np.cos(angle),np.sin(angle)))
    remaining=np.ones(p.shape[:-1]);current_births=None
    for age,weight in zip(AGES,WEIGHTS,strict=True):
        combined=np.zeros((*p.shape[:-1],4))
        for field,period in zip(fields,lengths,strict=True):
            rewind=downwind*(phase_speed(period,len(field),wind,fetch)-.02*wind)*age
            combined+=sample_grid(field,period,p+rewind)
        births=foam_birth(combined,hs,threshold,wind)
        if age==0:current_births=births
        remaining*=1.-weight*births
    film=p-downwind*(.02*wind)*time
    patch=breakup(film,downwind,footprint)
    aged=np.clip((1.-remaining)*patch*bubble_film(film,footprint)*max(0.,strength),0.,1.)
    fresh=np.clip(.92*current_births*patch*max(0.,strength),0.,1.)
    result=1.-(1.-aged)*(1.-fresh)
    return result*smooth(.03,.45,np.clip(fade,0.,1.))


def micro_wavelengths(version=2):
    """Linear i*4+j order for32 unique radial modes; v1 is historical8."""
    if version==1:return .045*1.52**np.arange(8)
    if version!=2:raise ValueError('Unknown optical micro phase version')
    i=np.repeat(np.arange(8),4);j=np.tile(np.arange(4),8);index=i*4+j+1
    radial=np.mod(index*.4142135623730951+.29,1.)
    exponent=i+.25*(j-1.5)+.12*(radial-.5)
    return .045*1.52**exponent


def micro_phase(time,version=2):
    if not np.isfinite(time):raise ValueError('Nonfinite optical micro time')
    k=2*np.pi/micro_wavelengths(version)
    # Reduce each full double-precision dispersive phase independently. Scaling
    # an already wrapped base-band phase is discontinuous at every base wrap.
    return np.fmod(np.sqrt(9.80665*k+.000074*k**3)*time,2*np.pi).astype('float32')


def combine_wake_optics(ocean_enu,wake_east_south,fade=1.):
    """Diagnostic composition: output EN slopes, variance, union-film opacity."""
    ocean=np.asarray(ocean_enu);wake=np.asarray(wake_east_south);result=ocean.copy()
    if ocean.shape!=wake.shape or ocean.shape[-1]!=4:raise ValueError('Optical field shape')
    gate=smooth(.03,.45,np.clip(fade,0.,1.))
    result[...,:2]+=wake[...,:2]*(1.,-1.)*np.asarray(gate)[...,None]
    result[...,2]+=np.maximum(0.,wake[...,3])*gate
    result[...,3]+=(1.-result[...,3])*np.clip(wake[...,2],0.,1.)*gate
    return result
