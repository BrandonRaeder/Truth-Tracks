"""Bounded geoid-difference fields; never equate national and global heights."""
import hashlib
import io
from pathlib import Path
import math
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.windows import Window,from_bounds as bounds_window
from rasterio.warp import reproject,Resampling
from raster_budget import RasterBudget

ROOT=Path(__file__).resolve().parents[1]
GRIDS={
 'rednap_canarias':('https://cdn.proj.org/es_ign_egm08-rednap-canarias.tif','CC BY 4.0','https://cdn.proj.org/es_ign_README.txt'),
 'rednap_mainland':('https://cdn.proj.org/es_ign_egm08-rednap.tif','CC BY 4.0','https://cdn.proj.org/es_ign_README.txt'),
 'egm2008':('https://cdn.proj.org/us_nga_egm08_25.tif','Public Domain','https://cdn.proj.org/us_nga_README.txt')}


def sample_grid(key,bbox,size,budget):
    url,license,license_url=GRIDS[key]
    with budget.open(url) as src:
        if src.count!=1 or src.dtypes[0]!='float32' or not src.crs.is_geographic:
            raise ValueError('Geoid must be a single geographic float grid')
        # Grids describe point samples. Require a full interpolation stencil,
        # not merely a bbox intersection or extrapolated edge values.
        if not (src.bounds.left+src.res[0]<=bbox[0]<bbox[2]<=src.bounds.right-src.res[0] and
                src.bounds.bottom+src.res[1]<=bbox[1]<bbox[3]<=src.bounds.top-src.res[1]):
            raise ValueError('Geoid footprint lacks interpolation support')
        win=bounds_window(*bbox,transform=src.transform)
        x=max(0,math.floor(win.col_off)-2);y=max(0,math.floor(win.row_off)-2)
        right=min(src.width,math.ceil(win.col_off+win.width)+2);bottom=min(src.height,math.ceil(win.row_off+win.height)+2)
        window=Window(x,y,right-x,bottom-y);data=src.read(1,window=window,masked=True)
        if np.ma.getmaskarray(data).any() or not np.isfinite(data).all():raise ValueError('Geoid window contains missing samples')
        transform=src.window_transform(window);values=np.asarray(data,dtype=np.float32)
        tags=src.tags();band_tags=src.tags(1);description=src.descriptions[0]
        target=np.full((size[1],size[0]),np.nan,dtype=np.float64)
        # Read coordinates in the grid's own compatible geographic frame. This
        # does not model epoch-dependent REGCAN95/ETRS89 to WGS84 movement.
        reproject(values,target,src_transform=transform,src_crs=src.crs,
            dst_transform=from_bounds(*bbox,*size),dst_crs=src.crs,resampling=Resampling.bilinear,dst_nodata=np.nan)
        if not np.isfinite(target).all():raise ValueError('Geoid interpolation has unsupported pixels')
        memory=rasterio.io.MemoryFile()
        with memory.open(driver='GTiff',width=values.shape[1],height=values.shape[0],count=1,dtype='float32',
                         crs=src.crs,transform=transform,compress='deflate') as dst:
            dst.write(values,1);dst.update_tags(**tags);dst.update_tags(1,**band_tags)
            if description:dst.set_band_description(1,description)
        payload=memory.read();memory.close()
    sha=hashlib.sha256(payload).hexdigest();folder=ROOT/'data/geoid';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(key+'_'+sha[:16]+'.tif');path.write_bytes(payload)
    return target,dict(file=path.relative_to(ROOT).as_posix(),sha256=sha,source=url,license=license,license_url=license_url,
        window=[x,y,right-x,bottom-y],point_grid_spacing_degrees=list(src.res),description=description)


def rednap_to_egm2008(bbox,size,cache,canary):
    budget=RasterBudget(cache,maximum=16*1024**2,per_asset=8*1024**2,max_assets=2)
    national,national_ref=sample_grid('rednap_canarias' if canary else 'rednap_mainland',bbox,size,budget)
    global_geoid,global_ref=sample_grid('egm2008',bbox,size,budget)
    delta=national-global_geoid
    if not np.isfinite(delta).all() or np.max(abs(delta))>20:raise ValueError('Unexpected national/global geoid difference')
    return delta,dict(model='H_EGM2008 = H_EGM08_REDNAP + N_REDNAP - N_EGM2008',
        operation='Bilinear interpolation of documented PROJ geoid grids; positive geoid undulation raises physical height to ellipsoid.',
        minimum_shift_m=float(delta.min()),maximum_shift_m=float(delta.max()),grids=[national_ref,global_ref],range_budget=budget.summary(),
        limitations='Geoid-model alignment, not surveyed point accuracy. Compatible horizontal geographic coordinates are used without epoch-dependent deformation or tide-system refinement.')
