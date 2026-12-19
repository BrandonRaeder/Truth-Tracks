"""Search for a vehicle-feasible connector inside an unchanged pavement area.

This offline geometry kernel proposes bounded normal offsets with zero endpoint
position/tangent/curvature changes. Accepted geometry still requires traffic,
speed, waiting-point and collision revalidation before runtime use.
"""
import math
import numpy as np
import shapely
from shapely.geometry import LineString,box
from shapely.ops import substring
from vehicle_pose import reconstruct


def sample(line,step=.1):
    distances=np.linspace(0,line.length,max(2,math.ceil(line.length/step)+1))
    return shapely.get_coordinates(shapely.line_interpolate_point(line,distances))


def offset_path(points,amplitude,skew,bow=0.):
    p=np.asarray(points);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];t=s/s[-1]
    tangent=np.gradient(p,s,axis=0);tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    normal=np.column_stack((-tangent[:,1],tangent[:,0]))
    # t^3(1-t)^3 has zero value and first two derivatives at both ends.
    z=2*t-1
    displacement=64*t**3*(1-t)**3*(amplitude+skew*z+bow*(z*z-.2))
    return p+normal*displacement[:,None]


def evaluate(prefix,connector,suffix,pavement,step_m=.1):
    front=np.vstack((prefix,connector[1:],suffix[1:]));delta=prefix[1]-prefix[0]
    centre,yaw=reconstruct(front,math.atan2(delta[1],delta[0]),1.)
    direction=np.column_stack((np.cos(yaw),np.sin(yaw)));right=np.column_stack((-np.sin(yaw),np.cos(yaw)))
    v=np.gradient(centre,axis=0);omega=np.gradient(yaw);rear_speed=np.sum(v*direction,axis=1)
    steering=np.abs(np.degrees(np.arctan2(2.65*omega,np.maximum(rear_speed,1e-12))))
    start=max(0,len(prefix)-2);end=min(len(front)-1,len(prefix)+len(connector)+math.ceil(4.5/step_m))
    c=centre[start:end];f=direction[start:end];r=right[start:end]
    corners=np.array([c+x*2.2*f+y*.9*r for x,y in [(1,1),(1,-1),(-1,-1),(-1,1)]]).transpose(1,0,2)
    bodies=shapely.polygons(corners)
    coverage=shapely.area(shapely.intersection(bodies,pavement))/(4.4*1.8)
    maximum=float(steering[start:end].max());minimum=float(coverage.min())
    return {'passed':minimum>=.999 and maximum<=35,'minimum_body_coverage_fraction':minimum,'maximum_steering_deg':maximum,'outside_pose_count':int(np.sum(coverage<.999)),'poses_checked':len(c),'mean_uncovered_fraction':float(np.mean(1-np.clip(coverage,0,1)))}


def plan(incoming,connector,outgoing,pavement,approach_m=0.,departure_m=0.):
    incoming=LineString(incoming);outgoing=LineString(outgoing);original=LineString(connector)
    if min(incoming.length,outgoing.length,original.length)<1.:raise ValueError('Insufficient connector context')
    if not all(math.isfinite(v) and v>=0 for v in (approach_m,departure_m)) or incoming.length-approach_m<4.4 or outgoing.length-departure_m<1:raise ValueError('Insufficient approach/departure context')
    parts=[]
    if approach_m:parts.extend(substring(incoming,incoming.length-approach_m,incoming.length).coords)
    parts.extend(list(original.coords)[1:] if parts else original.coords)
    if departure_m:parts.extend(list(substring(outgoing,0,departure_m).coords)[1:])
    movement=LineString(parts)
    prefix=sample(substring(incoming,max(0,incoming.length-approach_m-20),incoming.length-approach_m));base=sample(movement);suffix=sample(substring(outgoing,departure_m,min(departure_m+12,outgoing.length)))
    if np.linalg.norm(prefix[-1]-base[0])>1e-5 or np.linalg.norm(base[-1]-suffix[0])>1e-5:raise ValueError('Disconnected movement geometry')
    # Bound the GEOS workload without changing any relevant road boundary.
    # Six metres exceeds the coefficient bound plus the body half-diagonal.
    points=np.vstack((prefix,base,suffix));lo=points.min(axis=0)-6.;hi=points.max(axis=0)+6.
    local_bounds=box(*lo,*hi)
    pavement=pavement.intersection(local_bounds)
    initial=evaluate(prefix,base,suffix,pavement);best=initial;best_path=base;best_controls=(0.,0.,0.)
    def score(result,controls):
        if result['passed']:return (-1.,sum(abs(c) for c in controls))
        return (100*(1-result['minimum_body_coverage_fraction'])+10*result['mean_uncovered_fraction']+max(0,result['maximum_steering_deg']-35),0.)
    if not initial['passed']:
        for amplitude in [-1.,-.75,-.5,-.25,0.,.25,.5,.75,1.]:
            for skew in [-.5,0.,.5]:
                for bow in [-.5,0.,.5]:
                    if amplitude==skew==bow==0:continue
                    controls=(amplitude,skew,bow);candidate=offset_path(base,*controls);result=evaluate(prefix,candidate,suffix,pavement)
                    if score(result,controls)<score(best,best_controls):best=result;best_path=candidate;best_controls=controls
        for step in [.125,.0625,.03125,.015625]:
            for iteration in range(2):
                centre_controls=best_controls
                for da in [-step,0.,step]:
                    for db in [-step,0.,step]:
                        for dc in [-step,0.,step]:
                            controls=tuple(a+b for a,b in zip(centre_controls,(da,db,dc)))
                            if max(map(abs,controls))>1. or da==db==dc==0:continue
                            candidate=offset_path(base,*controls);result=evaluate(prefix,candidate,suffix,pavement)
                            if score(result,controls)<score(best,best_controls):best=result;best_path=candidate;best_controls=controls
    coarse=best
    if best['passed']:
        prefix=sample(substring(incoming,max(0,incoming.length-approach_m-20),incoming.length-approach_m),.025)
        suffix=sample(substring(outgoing,departure_m,min(departure_m+12,outgoing.length)),.025)
        base=sample(movement,.025);best_path=offset_path(base,*best_controls)
        best=evaluate(prefix,best_path,suffix,pavement,.025)
    return {'initial':initial,'coarse_candidate':coarse,'candidate':best,'verification_step_m':.025 if coarse['passed'] else .1,'accepted':best['passed'],'amplitude_m':best_controls[0],'skew_m':best_controls[1],'bow_m':best_controls[2],'approach_extension_m':approach_m,'departure_extension_m':departure_m,'maximum_path_shift_m':float(np.linalg.norm(best_path-base,axis=1).max()),'points':best_path.tolist(),'limitations':['Geometry proposal only; not yet applied to SUMO or Unreal','Current 4.4 x 1.8 m car with 2.65 m wheelbase','Sampled steady-path envelope; speed and live traffic checks still required','Pavement boundary remains unchanged','Approach/departure extensions require route-specific vehicle intent; do not overwrite shared external lanes']}
