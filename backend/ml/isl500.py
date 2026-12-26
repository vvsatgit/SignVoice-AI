"""Research-only ISL500 landmark retrieval. Run from backend."""
import json, re, hashlib, time, urllib.request as http, urllib.parse, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

ROOT = Path('data/datasets')
RAW = ROOT/'raw'/'isl500'
META = ROOT/'metadata'
SOURCE = 'https://huggingface.co/datasets/ISL500/ISL-DATA'
API = SOURCE.replace('/datasets/', '/api/datasets/')+'/tree/main/Landmarks/MediaPipe/'
def read(url, limit=3000000):
    for i in range(4):
        try:
            with http.urlopen(url,timeout=25) as r:
                return r.read(limit), r.headers
        except OSError:
            if i == 3: raise
            time.sleep(2**i)

def index(user):
    name = f'ISL_DATA_USER{user:03d}'
    cache = META/(name+'.json')
    if cache.exists(): return json.loads(cache.read_text())
    url = API+name
    rows = []
    while url:
        data, headers = read(url)
        for item in json.loads(data):
            if item['path'].endswith('.h5'):
                rows.append([item['path'], item['size'],item['lfs']['oid']])
        match = re.search(r'<([^>]+)>; rel="next"',headers.get('Link',''))
        url = match[1] if match else None
        if url and not url.startswith(API): raise ValueError(url)
    cache.write_text(json.dumps(rows))
    print(name,len(rows),flush=True)
    return rows

def download(row):
    path,size,sha = row
    target = RAW/(sha+'.h5')
    if target.exists(): return
    try:
        data,_ = read(SOURCE+'/resolve/main/'+urllib.parse.quote(path))
        if len(data)!=size or hashlib.sha256(data).hexdigest()!=sha: raise ValueError(path)
        tmp = target.with_suffix('.part')
        tmp.write_bytes(data)
        tmp.replace(target)
    except Exception as exc: print(path,str(exc)[:100],flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',type=int,default=0)
    parser.add_argument('--takes',type=int,default=1)
    args=parser.parse_args()
    META.mkdir(parents=True,exist_ok=True)
    RAW.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        users=list(pool.map(index,range(1,16)))
    registry=defaultdict(lambda:defaultdict(list))
    for user,rows in enumerate(users):
        for row in rows:
            registry[Path(row[0]).name.split('__')[0]][user].append(row)
    targets=json.loads(Path('../frontend/src/targets.json').read_text()) if Path('../frontend/src/targets.json').exists() else {}
    labels=sorted(registry,key=lambda s:(s.upper() not in targets,-len(registry[s]),s))
    print(len(labels),labels[:15],flush=True)
    selection=[r for i in range(args.takes) for s in labels[:args.download] for group in registry[s].values() for r in group[i:i+1]]
    size=sum(r[1] for r in selection)
    print(len(selection),size,flush=True)
    if size>2e9 or shutil.disk_usage(ROOT).free < size*3: raise ValueError('Check disk budget')
    if selection:
        (META/'selection.json').write_text(json.dumps(selection))
        with ThreadPoolExecutor(10) as pool:
            list(pool.map(download,selection))
