"""Select bounded context imagery from the scene's geographic source profile."""
from context_features import imagery_mosaic
from global_rasters import download_global
from naip_context import download as download_naip
from prepare_rasters import download as download_service
from swiss_rasters import download_swiss
from spain_imagery import download as download_pnoa,CoverageUnavailable


def download(scene,bbox,size,cache):
    if size not in (2048,4096):raise ValueError('Context display supports 2048 or 4096 samples')
    profile=scene.get('raster_profile',{})
    regional=profile.get('regional_imagery',{})
    pnoa_warning=None
    if regional.get('id')=='ign_pnoa':
        try:return download_pnoa(bbox,size,cache,regional.get('preferred_year'))
        except CoverageUnavailable as error:pnoa_warning=str(error)
    if profile.get('id')=='swiss_open':
        return download_swiss('imagery',bbox,size,cache,profile.get('imagery_preferred_product_year'))
    if profile.get('id')=='global_baseline':
        path,meta=download_global('imagery',bbox,size,cache,profile['imagery_year'])
        if pnoa_warning:meta={**meta,'source_selection_warning':{'attempted_provider':'IGN PNOA','fallback':meta['provider'],'reason':pnoa_warning}}
        return path,meta
    # The core retains its finest regional provider. US display surroundings
    # now prefer dated NAIP windows instead of an independently chosen mosaic.
    # Source dates can still differ where the core uses finer regional imagery.
    try:
        result=download_naip(bbox,size,cache)
        return result
    except (RuntimeError,ValueError,OSError) as error:
        # Coastal/no-coverage and service outages must remain usable. Preserve
        # the fallback's own provider and explicitly report loss of date control.
        reason=type(error).__name__
    path,meta=imagery_mosaic(bbox,cache) if size==4096 else download_service('imagery',bbox,size,cache)
    return path,{**meta,'source_selection_warning':{
        'attempted_provider':'USDA NAIP via Microsoft Planetary Computer',
        'failure_type':reason,'fallback':'USGS NAIP service mosaic; acquisition dates are not pinned',
        'limitation':'Color/date continuity with the detailed core is not guaranteed.'}}
