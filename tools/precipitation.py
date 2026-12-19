"""Missing-aware precipitation sampling and explicitly inferred habitat strength."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


class PrecipitationSampler:
    def __init__(self,reference,root=ROOT):
        path=(root/reference['file']).resolve()
        if not path.is_relative_to((root/'data/ecology').resolve()):raise ValueError('Precipitation must be a local ecology product')
        payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=reference['sha256']:raise ValueError('Precipitation crop hash mismatch')
        data=json.loads(payload)
        if data['schema_version']!=1 or data['source']['period']!='1981-2010':raise ValueError('Unsupported precipitation product')
        self.fields={}
        for name in ('annual_mm','driest_month_mm'):
            field=data['fields'][name];a=np.asarray(field['values'],dtype=float);bounds=field['bounds_lon_lat'];w,s,e,n=bounds
            if a.shape!=(field['height'],field['width']) or min(a.shape)<2 or not all(map(math.isfinite,bounds)) or not w<e or not s<n:
                raise ValueError('Invalid precipitation crop shape/bounds')
            if (a[np.isfinite(a)]<0).any() or np.isinf(a).any():raise ValueError('Invalid precipitation magnitude')
            self.fields[name]=(bounds,a)

    def at(self,lon,lat):
        result=[]
        for bounds,a in self.fields.values():
            w,s,e,n=bounds
            x=(lon-w)/(e-w)*a.shape[1]-.5;y=(n-lat)/(n-s)*a.shape[0]-.5
            if not math.isfinite(x+y) or x<0 or y<0 or x>a.shape[1]-1 or y>a.shape[0]-1:result.append(None);continue
            i=min(math.floor(x),a.shape[1]-2);j=min(math.floor(y),a.shape[0]-2);u=x-i;v=y-j
            weights=np.array([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v]);values=a[j:j+2,i:i+2].ravel();needed=weights>1e-12
            result.append(float(np.dot(values[needed],weights[needed])) if np.isfinite(values[needed]).all() else None)
        return tuple(result)


def habitat(annual,driest_month,fallback):
    """Appearance prior, not a water balance or ecological abundance estimate."""
    if annual is None:return fallback
    if not math.isfinite(annual) or annual<0:raise ValueError('Invalid annual precipitation')
    if driest_month is not None and (not math.isfinite(driest_month) or driest_month<0):raise ValueError('Invalid dry-month precipitation')
    # Annual rainfall distinguishes ocean-facing wet forests from drier woods
    # within the same dry-summer class. Dry-month normals temper the result;
    # they do not select a season or predict current surface wetness.
    wet=float(np.clip((annual-500)/2500,0,1))
    perennial=0 if driest_month is None else float(np.clip(driest_month/100,0,1))
    return float(np.clip(.1+.75*wet+.15*perennial,0,1))
