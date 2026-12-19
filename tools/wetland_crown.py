"""Original irregular wetland crown geometry; appearance priors, not species fits.

No location inputs. Branch paths carry their descendants; foliage is attached
to terminal twigs instead of stacked on regularly spaced radial shelves.
"""
import math,random
import numpy as np

def unit(v):
    v=np.asarray(v,dtype=float);n=np.linalg.norm(v)
    if n<1e-10:raise ValueError('Degenerate crown direction')
    return v/n

def sample(path,t):
    f=np.clip(t,0,1)*(len(path)-1);i=min(int(f),len(path)-2)
    return path[i]*(1-(f-i))+path[i+1]*(f-i)

def bezier(a,b,c,d,n=9):
    t=np.linspace(0,1,n)[:,None];return (1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d

def generate(height,seed):
    if not math.isfinite(height) or not 3<=height<=30:raise ValueError('Unsupported authoring height')
    rng=random.Random(seed);vertices=[];faces=[];uv=[];nodes=[];attachments=[]
    def tube(path,radii,sides,root=False):
        start=len(vertices);distance=0
        for i,(p,r) in enumerate(zip(path,radii)):
            if i:distance+=np.linalg.norm(p-path[i-1])
            tangent=unit(path[min(i+1,len(path)-1)]-path[max(i-1,0)])
            a=np.cross(tangent,[0,1,0]);a=unit(a if np.linalg.norm(a)>.1 else np.cross(tangent,[1,0,0]));b=unit(np.cross(tangent,a))
            for j in range(sides+1):
                angle=j*math.tau/sides;flute=1+(max(0,1-p[2]/(height*.18))**2*.42*(.5+.5*math.cos(angle*7+seed))) if root else 1
                vertices.append((p+(a*math.cos(angle)+b*math.sin(angle))*r*flute).tolist());uv.append([j/sides*math.tau*r/.5,distance])
        for i in range(len(path)-1):
            for j in range(sides):
                v=start+i*(sides+1)+j;faces.append([v,v+1,v+sides+2,v+sides+1])
        faces.append([start+j for j in range(sides-1,-1,-1)])
        last=start+(len(path)-1)*(sides+1);faces.append([last+j for j in range(sides)])
    t=np.linspace(0,1,33);lean=rng.uniform(-.013,.013)*height
    trunk=np.column_stack((np.sin(t*2.7)*lean,np.sin(t*3.2+seed)*height*.008,t*height))
    tube(trunk,height*(.014*(1-t)**.85+.0005+.024*np.exp(-t*20)),24,True)
    count=round(14+height*.55);secondary=round(7+height*.2);terminal=3 if height<9 else 4;clusters=5 if height<9 else 6
    # Size controls an authored architectural palette, not inferred tree age.
    crown_base=.34 if height<9 else rng.uniform(.43,.55);centre_z=.74*height
    for branch in range(count):
        base_t=rng.uniform(crown_base,.83);base=sample(trunk,base_t)
        angle=branch*2.399963229728653+rng.uniform(-.8,.8);radial=np.array([math.cos(angle),math.sin(angle),0.]);side=np.array([-radial[1],radial[0],0.])
        end_z=height*rng.uniform(max(base_t+.04,.62),.965)
        envelope=math.sqrt(max(.05,1-((end_z-centre_z)/(height*.3))**2))
        length=height*rng.uniform(.19,.27)*envelope
        end=base+radial*length+side*rng.uniform(-.22,.22)*length;end[2]=end_z
        bend=side*length*rng.uniform(-.15,.15)
        p1=base+radial*length*.23+bend;p1[2]=base[2]+(end_z-base[2])*.58
        p2=base+radial*length*.68-bend;p2[2]=end_z+length*rng.uniform(-.12,.12)
        path=bezier(base,p1,p2,end);radius=height*.0045*rng.uniform(.7,1.2)*(1-base_t)**.3
        tube(path,np.linspace(radius,.0025,len(path)),8);attachments.append(dict(parent='trunk',point=base.tolist(),t=base_t))
        for twig in range(secondary):
            u=rng.uniform(.2,.98);start=sample(path,u);tangent=unit(sample(path,min(.999,u+.01))-sample(path,max(0,u-.01)))
            sign=-1 if twig%2 else 1;direction=unit(side*sign+radial*rng.uniform(.15,.7)+np.array([0,0,rng.uniform(-.25,.7)]))
            reach=length*rng.uniform(.22,.44)*(1-u*.38)
            tip=start+direction*reach;middle=start+direction*reach*.5+np.array([0,0,reach*rng.uniform(-.18,.18)])
            twig_path=bezier(start,start+tangent*reach*.2,middle,tip,5)
            tube(twig_path,np.linspace(min(radius*.45,.025),.0015,5),5);attachments.append(dict(parent='primary',point=start.tolist(),path=path.tolist(),t=u))
            for shoot in range(terminal):
                s=rng.uniform(.25,1);anchor=sample(twig_path,s)
                vector=unit(direction+radial*rng.uniform(-.6,.6)+side*rng.uniform(-.65,.65)+np.array([0,0,rng.uniform(-.6,.6)]))
                shoot_length=rng.uniform(.28,.55)*(height/12)**.15
                shoot_end=anchor+vector*shoot_length;shoot_path=np.stack([anchor,(anchor+shoot_end)*.5+np.array([0,0,rng.uniform(-.06,.06)]),shoot_end])
                tube(shoot_path,[.004,.002,.0007],4)
                for leaf in range(clusters):
                    p=sample(shoot_path,rng.uniform(.15,1))+np.array([rng.uniform(-.1,.1),rng.uniform(-.1,.1),rng.uniform(-.1,.1)])
                    axis=unit(vector+np.array([rng.uniform(-.5,.5),rng.uniform(-.5,.5),rng.uniform(-.7,.7)]))
                    across=unit(np.cross(axis,[0,0,1]));tilt=rng.uniform(-math.pi,math.pi)
                    across=unit(across*math.cos(tilt)+np.cross(axis,across)*math.sin(tilt));basis=np.column_stack((across,axis,np.cross(across,axis)))
                    nodes.append(dict(position=p.tolist(),basis=basis.tolist(),scale=rng.uniform(.78,1.08)))
    # Sparse broken lower limbs retain branch structure without a leafy shelf.
    for i in range(4):
        base_t=rng.uniform(.18,crown_base);base=sample(trunk,base_t);angle=rng.uniform(0,math.tau)
        direction=np.array([math.cos(angle),math.sin(angle),rng.uniform(-.2,.15)]);end=base+direction*height*rng.uniform(.025,.07)
        tube(np.stack([base,(base+end)*.5,end]),[height*.002,.008,.002],6)
    return dict(vertices=vertices,faces=faces,uv=uv,nodes=nodes,attachments=attachments,
                model=dict(primary_branches=count,secondary_per_branch=secondary,terminal_per_secondary=terminal,crown_base_fraction=crown_base,
                           source='Original ascending irregular limbs and terminal-twig foliage; unmeasured architecture/density prior'))
