"""Small dependency-free polygon helpers for the initial scene pipeline."""
import math

def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

def clean_ring(points):
    out=[]
    for p in points:
        if not out or math.dist(p[:2],out[-1][:2])>1e-4:
            out.append(p)
    if len(out)>1 and math.dist(out[0][:2],out[-1][:2])<1e-4:
        out.pop()
    changed=True
    while changed and len(out)>3:
        changed=False
        for i in range(len(out)):
            if abs(cross(out[i-1],out[i],out[(i+1)%len(out)]))<1e-5:
                out.pop(i); changed=True; break
    area=sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(out,out[1:]+out[:1]))*.5
    if area<0:
        out.reverse()
    return out

def triangulate(points):
    """Ear clipping for a simple CCW ring. Raises rather than filling bad geometry."""
    remaining=list(range(len(points)))
    triangles=[]
    while len(remaining)>3:
        for k,b in enumerate(remaining):
            a,c=remaining[k-1],remaining[(k+1)%len(remaining)]
            if cross(points[a],points[b],points[c])<=1e-7:
                continue
            inside=False
            for j in remaining:
                if j not in {a,b,c} and all(x>=-1e-7 for x in (cross(points[a],points[b],points[j]),cross(points[b],points[c],points[j]),cross(points[c],points[a],points[j]))):
                    inside=True; break
            if not inside:
                triangles.extend((a,b,c)); remaining.pop(k); break
        else:
            raise ValueError('Degenerate or nonsimple polygon')
    if len(remaining)==3:
        triangles.extend(remaining)
    return triangles
