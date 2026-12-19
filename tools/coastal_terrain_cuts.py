"""Sparse exact coastal cuts of existing DEM triangles; no new elevation data."""
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient


def polygon_parts(shape):
    if shape.geom_type=='Polygon':yield shape
    elif hasattr(shape,'geoms'):
        for child in shape.geoms:yield from polygon_parts(child)


def shore_cuts(terrain,water):
    width,height=terrain['width'],terrain['height']
    xs=np.linspace(terrain['west_m'],terrain['east_m'],width)
    ys=np.linspace(terrain['north_m'],terrain['south_m'],height)
    cuts=[];total=0;removed=0.
    shapely.prepare(water)
    for row in range(height-1):
        cells=shapely.box(xs[:-1],ys[row+1],xs[1:],ys[row])
        partial=shapely.intersects(water,cells)&~shapely.covers(water,cells)
        for col in np.flatnonzero(partial):
            # Match runtime terrain's NW/SW/NE and NE/SW/SE diagonal exactly.
            west,east=xs[col:col+2];north,south=ys[row:row+2]
            corners=[(west,north),(east,north),(west,south),(east,south)]
            pieces=[];area=0.
            for indices in [(0,2,1),(1,2,3)]:
                source=Polygon([corners[i] for i in indices])
                clipped=source.difference(water)
                area+=clipped.area
                for polygon in polygon_parts(clipped):
                    if polygon.area<1e-10:continue
                    for tri in shapely.constrained_delaunay_triangles(polygon).geoms:
                        pieces.extend(list(orient(tri,1).exterior.coords)[:3])
            delta=(east-west)*(north-south)-area
            if delta<1e-9:continue # Boundary contact alone changes no geometry.
            removed+=delta
            uv=np.asarray(pieces,dtype=float).reshape(-1,2)
            if len(uv):
                uv[:,0]=(uv[:,0]-west)/(east-west);uv[:,1]=(north-uv[:,1])/(north-south)
                uv=np.clip(np.round(uv,12),0,1)
                vertices,indices=np.unique(uv,axis=0,return_inverse=True)
            else:vertices=np.empty((0,2));indices=np.array([],dtype=int)
            total+=len(vertices)
            if total>250000 or len(cuts)>=100000:raise ValueError('Coastal terrain cuts exceed bounded mesh budget')
            cuts.append({'quad':int(row*(width-1)+col),'uv':vertices.tolist(),'triangles':indices.tolist()})
    return {'schema_version':1,'width':width,'height':height,'cuts':cuts,
            'vertices':total,'removed_partial_cell_area_m2':removed,
            'model':'Exact mapped marine-domain cut of each original terrain triangle; normalized quad coordinates, original diagonal retained. Elevation, normals and imagery coordinates interpolate the existing rendered triangle.',
            'limitations':'Mapped coastline accuracy and source DEM resolution remain unchanged. No shoreline elevation fitting, bathymetry, erosion or wave runup. Native Landscape uses runtime terrain for these sparse exact cuts.'}
