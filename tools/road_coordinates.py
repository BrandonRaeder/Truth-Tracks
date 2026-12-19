"""Shared longitudinal/lateral coordinates for all lanes of one SUMO edge.

Lane identity is discrete; world position must not be. A lateral coordinate
measured from the edge's right boundary is invariant when SUMO changes which
lane owns the front bumper. Interpolate the entire lane ribbon using that
coordinate. This does not smooth trajectories in time or bypass collisions.
"""
import bisect
import numpy as np


class LaneCurve:
    def __init__(self,points):
        self.p=np.asarray(points,dtype=float)
        self.s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(self.p,axis=0),axis=1))]
        if len(self.p)<2 or np.any(np.diff(self.s)<=1e-8):raise ValueError('Invalid road curve')
        self.t=np.gradient(self.p,self.s,axis=0)
        self.t/=np.linalg.norm(self.t,axis=1)[:,None]

    def at(self,fraction):
        distance=np.clip(fraction,0.,1.)*self.s[-1]
        j=min(max(bisect.bisect_right(self.s,distance)-1,0),len(self.s)-2)
        length=self.s[j+1]-self.s[j];t=(distance-self.s[j])/length
        a,b=self.p[j:j+2];u,v=self.t[j:j+2]
        point=(2*t**3-3*t*t+1)*a+(t**3-2*t*t+t)*length*u+(-2*t**3+3*t*t)*b+(t**3-t*t)*length*v
        derivative=(6*t*t-6*t)*a/length+(3*t*t-4*t+1)*u+(-6*t*t+6*t)*b/length+(3*t*t-2*t)*v
        tangent=derivative/np.linalg.norm(derivative)
        return point,tangent


class RoadCoordinates:
    revision=2
    def __init__(self,net):
        self.edges={};self.lanes={};self.internal={}
        for edge in net.getEdges():
            lanes=edge.getLanes();lengths=[lane.getLength() for lane in lanes]
            if edge.getID().startswith(':'):
                for lane in lanes:self.internal[lane.getID()]=(lane.getLength(),LaneCurve(lane.getShape()))
                continue
            if max(lengths)-min(lengths)>1e-5:raise ValueError('Lane ribbon needs a shared logical edge length')
            widths=np.array([lane.getWidth() for lane in lanes]);centres=np.cumsum(widths)-widths*.5
            curves=[LaneCurve(lane.getShape()) for lane in lanes]
            if any(1+min(0,(curve.s[-1]/lengths[0]-1)*1.875)<=.1 for curve in curves):raise ValueError('Lane length mismatch prevents a monotone shared road station')
            self.edges[edge.getID()]=(lengths[0],centres,curves)
            for i,lane in enumerate(lanes):self.lanes[lane.getID()]=(edge.getID(),i)

    def position(self,lane_id,distance,lateral):
        if lane_id in self.internal:
            # Internal edges may fan multiple connectors out of one incoming
            # lane. Their indices are not parallel road-ribbon coordinates.
            length,curve=self.internal[lane_id];point,tangent=curve.at(distance/length)
            return point+np.array([-tangent[1],tangent[0]])*lateral
        edge,index=self.lanes[lane_id];length,centres,curves=self.edges[edge]
        fraction=np.clip(distance/length,0.,1.);coordinate=centres[index]+lateral
        def sample(curve):
            # Offset curves can have different arc lengths. Use a monotone
            # spatial station warp with unit metric at both boundaries, rather
            # than changing physical speed abruptly on entering/leaving an edge.
            blend=fraction**3*(10+fraction*(-15+6*fraction))
            arc=distance+(curve.s[-1]-length)*blend
            return curve.at(arc/curve.s[-1])
        if len(curves)==1:
            point,tangent=sample(curves[0])
            return point+np.array([-tangent[1],tangent[0]])*lateral
        # The result depends only on edge, distance and absolute lateral
        # coordinate, never on which lane currently owns the vehicle.
        positions=np.array([sample(curve)[0] for curve in curves])
        slopes=np.gradient(positions,centres,axis=0)
        if coordinate<=centres[0]:return positions[0]+(coordinate-centres[0])*slopes[0]
        if coordinate>=centres[-1]:return positions[-1]+(coordinate-centres[-1])*slopes[-1]
        j=bisect.bisect_right(centres,coordinate)-1;span=centres[j+1]-centres[j];t=(coordinate-centres[j])/span
        a,b=positions[j:j+2];u,v=slopes[j:j+2]
        return (2*t**3-3*t*t+1)*a+(t**3-2*t*t+t)*span*u+(-2*t**3+3*t*t)*b+(t**3-t*t)*span*v
