"""Rigid passenger-body pose from a prescribed front-bumper trajectory.

Integrate a no-lateral-slip rear-axle constraint, rather than subtracting a
rotating offset using the traffic simulator's instantaneous display angle.
This is a kinematic bicycle approximation, not suspension/tire-force dynamics.
"""
import math
import numpy as np


def reconstruct(front,initial_yaw,step,front_to_rear_axle=3.4,front_to_centre=2.2):
    front=np.asarray(front,dtype=float)
    if front.ndim!=2 or front.shape[1]!=2 or len(front)<1 or not np.isfinite(front).all():raise ValueError('Invalid front trajectory')
    if not 0<front_to_centre<front_to_rear_axle or not math.isfinite(step) or step<=0:raise ValueError('Invalid passenger vehicle dimensions or timestep')
    yaw=np.empty(len(front));yaw[0]=initial_yaw
    for i in range(1,len(front)):
        vx,vy=(front[i]-front[i-1])/step
        def rate(angle):return (-vx*math.sin(angle)+vy*math.cos(angle))/front_to_rear_axle
        previous=yaw[i-1];a=rate(previous);b=rate(previous+a*step*.5);c=rate(previous+b*step*.5);d=rate(previous+c*step)
        yaw[i]=previous+step*(a+2*b+2*c+d)/6
    direction=np.column_stack((np.cos(yaw),np.sin(yaw)))
    return front-front_to_centre*direction,yaw
