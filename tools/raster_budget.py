"""A shared, hard range budget across sequential raster windows."""
from contextlib import contextmanager
from urllib.request import Request,urlopen
import rasterio
from bounded_cog import BoundedCOG

class RasterBudget:
    def __init__(self,cache,maximum=96*1024**2,per_asset=16*1024**2,max_assets=256):
        self.cache=cache;self.maximum=maximum;self.per_asset=per_asset;self.max_assets=max_assets;self.readers={}
    @property
    def used(self):return sum(r.requested_bytes for r in self.readers.values())
    @property
    def transferred(self):return sum(r.transferred for r in self.readers.values())
    @contextmanager
    def open(self,url,**options):
        if url not in self.readers:
            if len(self.readers)>=self.max_assets:raise ValueError('Raster source-count budget exceeded')
            with urlopen(Request(url,method='HEAD',headers={'User-Agent':'TruthTracks/0.1 bounded imagery'}),timeout=30) as response:
                size=int(response.headers['Content-Length']);etag=response.headers.get('ETag')
            self.readers[url]=BoundedCOG(url,size,etag,self.cache,max_bytes=min(self.per_asset,self.maximum-self.used))
        reader=self.readers[url]
        reader.max_bytes=min(self.per_asset,reader.requested_bytes+self.maximum-self.used)
        try:
            with rasterio.open(url,opener=reader.open,**options) as source:yield source
        except rasterio.errors.RasterioError as error:
            raise ValueError(f'Bounded raster read failed: asset ranges={reader.requested_bytes}, shared ranges={self.used}, asset limit={reader.max_bytes}, url={url}') from error
        if self.used>self.maximum:raise AssertionError('Shared raster transfer budget was exceeded')
    def summary(self):
        return {'range_limit_bytes':self.maximum,'unique_range_bytes':self.used,'transferred_bytes':self.transferred,
            'assets':[{'url':url,'etag':reader.etag,'source_bytes':reader.size,'unique_range_bytes':reader.requested_bytes,'transferred_bytes':reader.transferred} for url,reader in self.readers.items()]}
