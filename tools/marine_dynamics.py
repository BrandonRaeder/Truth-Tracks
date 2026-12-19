"""SI adapter for the pinned MIT PythonVehicleSimulator Clarke 1983 model.

Generic displacement-hull coefficients, not identification of a named vessel.
No planing, wave RAOs, shallow-water corrections or validated vessel envelope.
"""
import math
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor/marine'))
from python_vehicle_simulator.vehicles.shipClarke83 import shipClarke83
from python_vehicle_simulator.lib.models import clarke83

def clamp(x,a,b):return min(b,max(a,x))
def angle(x):return math.atan2(math.sin(x),math.cos(x))

class Vessel:
    def __init__(self,length=18,beam=5,draft=1.5,position=(0,0),heading=0,speed=3,block_coefficient=.6):
        if not all(math.isfinite(v) and v>0 for v in [length,beam,draft]) or not 2<length/beam<12:raise ValueError('Unsupported hull proportions')
        if not math.isfinite(block_coefficient) or not .1<=block_coefficient<=.95:raise ValueError('Unsupported displacement block coefficient')
        self.length=length;self.beam=beam;self.draft=draft;self.rho=1025.;self.mass=self.rho*length*beam*draft*block_coefficient
        self.model=shipClarke83('headingAutopilot',math.degrees(heading),length,beam,draft,block_coefficient)
        self.model.psi_d=heading;self.rudder=0.;self.time=0
        self.M,self.N=clarke83(speed,length,beam,draft,block_coefficient,self.model.R66,0,length)
        self.thrust=self.N[0,0]*speed/.9
        self.state=np.array([*position,heading,speed,0.,0.],dtype=float)
    @staticmethod
    def velocity(state):
        _,_,yaw,u,v,r=state;return np.array([u*math.cos(yaw)-v*math.sin(yaw),u*math.sin(yaw)+v*math.cos(yaw),r])
    def step(self,dt,heading,speed,current=(0,0)):
        if not 0<dt<=.1:raise ValueError('Use bounded marine integration steps')
        e,n,yaw,u,v,r=self.state;model=self.model
        model.V_c=math.hypot(*current);model.beta_c=math.atan2(current[1],current[0])
        eta=np.array([e,n,0,0,0,yaw]);nu=np.array([u,v,0,0,0,r])
        model.ref=math.degrees(yaw+angle(heading-yaw))
        prior_integral=model.e_int;raw=float(model.headingAutopilot(eta,nu,dt)[0])
        command=clamp(raw,-math.radians(30),math.radians(30))
        if raw!=command:model.e_int=prior_integral
        # Upstream uses a first-order actuator; bound the command so that its
        # Euler update also respects a 5 degree/s actuator rate.
        command=self.rudder+clamp(command-self.rudder,-math.radians(5)*model.T_delta,math.radians(5)*model.T_delta)
        demanded=self.N[0,0]*max(0,speed)/.9+(speed-u)*self.mass*.025
        demanded=clamp(demanded,-self.mass*.08,self.mass*.35)
        self.thrust+=clamp(demanded-self.thrust,-self.mass*.025*dt,self.mass*.025*dt)
        model.tau_X=self.thrust
        new_nu,actuator=model.dynamics(eta,nu,np.array([self.rudder]),np.array([command]),dt)
        self.rudder=float(actuator[0]);new=self.state.copy();new[3:]=new_nu[[0,1,5]];new[2]+=dt*(r+new_nu[5])*.5
        new[:2]+=dt*(self.velocity(self.state)[:2]+self.velocity(new)[:2])*.5
        self.state=new;self.time+=dt
        if not np.isfinite(self.state).all():raise RuntimeError('Marine integrator diverged')
        return self.state.copy()

def visual_waves(east,north,time):
    """Current shared renderer's two height waves, away from shoreline fade."""
    value=0.;gradient=np.zeros(2);vertical_velocity=0.
    for amplitude,length,direction,phase in [(.12,24,(.8,-.6),0),(.035,9,(-.28,-.96),1.3)]:
        k=2*math.pi/length;omega=math.sqrt(9.80665*k);d=np.array(direction);p=k*(east*d[0]+north*d[1])-omega*time+phase
        value+=amplitude*math.sin(p);gradient+=amplitude*k*math.cos(p)*d;vertical_velocity-=amplitude*omega*math.cos(p)
    return value,gradient,vertical_velocity

if __name__=='__main__':
    for length,beam,draft in [(18,5,1.5),(150,24,7)]:
        ship=Vessel(length,beam,draft);history=[]
        for i in range(120*120):history.append(ship.step(1/120,math.radians(35) if i>1200 else 0,3))
        a=np.array(history);print(length,'final',a[-1],'maximum yaw rate',abs(a[:,5]).max())
