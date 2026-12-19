"""Upgrade an existing NAIP scene when screened finer regional coverage exists."""
import argparse
import json
from pathlib import Path
from regional_imagery import prepare

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--cache-gib',type=float,default=2);p.add_argument('--max-size',type=int,default=8192);a=p.parse_args()
    result=prepare(a.scene,json.loads(a.catalog.read_text()),a.cache_gib,a.max_size)
    print(json.dumps(result),flush=True)
