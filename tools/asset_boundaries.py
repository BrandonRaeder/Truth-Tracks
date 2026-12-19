"""Recover simple opening rims after welding coincident sharp-edge vertices."""
from collections import Counter,defaultdict

def boundary_loops(points,faces,precision=5):
    keys={};canonical=[];positions=[]
    for point in points:
        key=tuple(round(float(v),precision) for v in point)
        if key not in keys:keys[key]=len(positions);positions.append(tuple(float(v) for v in point))
        canonical.append(keys[key])
    edges=Counter()
    for face in faces:
        ids=[canonical[i] for i in face]
        for a,b in zip(ids,ids[1:]+ids[:1]):
            if a!=b:edges[tuple(sorted((a,b)))]+=1
    boundary={edge for edge,count in edges.items() if count==1};adjacent=defaultdict(list)
    for a,b in boundary:adjacent[a].append(b);adjacent[b].append(a)
    if any(len(v)!=2 for v in adjacent.values()):raise ValueError('Opening rim branches; explicit mesh repair required')
    loops=[]
    while boundary:
        first,second=min(boundary);loop=[first];previous,current=first,second
        boundary.remove(tuple(sorted((first,second))))
        while current!=first:
            loop.append(current);following=next(n for n in adjacent[current] if n!=previous)
            edge=tuple(sorted((current,following)))
            if edge not in boundary:raise ValueError('Opening rim is not a simple cycle')
            boundary.remove(edge);previous,current=current,following
        if len(loop)<3:raise ValueError('Degenerate rim')
        loops.append([positions[i] for i in loop])
    return loops
