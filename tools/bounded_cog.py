"""Read cloud rasters through GDAL's Python opener with a hard transfer budget."""
import hashlib
import io
import urllib.request


class BoundedCOG:
    def __init__(self,url,size,etag,cache,max_bytes=16*1024**2,block_size=65536,opener=urllib.request.urlopen):
        if not url.startswith('https://') or not 0<size<8*1024**3 or not etag or max_bytes<block_size or block_size<1:
            raise ValueError('Invalid bounded raster source')
        self.url=url;self.size=size;self.etag=etag;self.cache=cache;self.max_bytes=max_bytes;self.block_size=block_size;self.opener=opener
        self.transferred=0;self.served_blocks={};self.requested_bytes=0

    def block(self,start):
        if start in self.served_blocks:return self.served_blocks[start]
        end=min(self.size,start+self.block_size)-1;count=end-start+1
        if self.requested_bytes+count>self.max_bytes:raise ValueError('Raster range budget exceeded')
        self.requested_bytes+=count
        key='truthtracks://cog-range/'+hashlib.sha256(f'{self.url}\n{self.etag}\n{start}:{end}'.encode()).hexdigest()
        hit=self.cache.get(key)
        if hit:payload=hit[0].read_bytes()
        else:
            request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}','If-Match':self.etag,'Accept-Encoding':'identity','User-Agent':'TruthTracks/0.1 bounded geospatial acquisition'})
            with self.opener(request,timeout=30) as response:
                if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}' or response.headers.get('ETag')!=self.etag:
                    raise ValueError('Raster range or source identity mismatch')
                payload=response.read(count+1)
            if len(payload)!=count:raise ValueError('Truncated or oversized raster range')
            self.transferred+=count;self.cache.put(key,payload,{'source_url':self.url,'etag':self.etag,'start':start,'end':end})
        if len(payload)!=count:raise ValueError('Invalid cached raster block')
        self.served_blocks[start]=payload;return payload

    def open(self,path,mode='rb'):
        if path!=self.url or mode not in ('r','rb'):raise FileNotFoundError(path)
        return RangeFile(self)


class RangeFile(io.RawIOBase):
    def __init__(self,source):super().__init__();self.source=source;self.pos=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        if whence not in (0,1,2):raise ValueError('Invalid seek origin')
        position=offset+(0 if whence==0 else self.pos if whence==1 else self.source.size)
        if not 0<=position<=self.source.size:raise ValueError('Raster seek outside source')
        self.pos=position;return position
    def read(self,size=-1):
        count=self.source.size-self.pos if size<0 else min(size,self.source.size-self.pos)
        if count>self.source.max_bytes:raise ValueError('Unbounded raster read refused')
        output=bytearray()
        while count:
            start=self.pos//self.source.block_size*self.source.block_size;block=self.source.block(start);offset=self.pos-start
            n=min(count,len(block)-offset);output.extend(block[offset:offset+n]);self.pos+=n;count-=n
        return bytes(output)
    def readinto(self,buffer):
        data=self.read(len(buffer));buffer[:len(data)]=data;return len(data)
