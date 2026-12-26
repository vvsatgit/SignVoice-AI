"""Import the CC BY-NC-SA 4.0 INCLUDE MediaPipe derivative without changing the archive."""
import argparse, hashlib, json, re, shutil, urllib.request, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .dataset import canonical_label, save_sample
from .landmarks import normalise_frame

SOURCE = 'https://www.kaggle.com/datasets/ushnish/include-mediapipe'
LICENSE = 'CC BY-NC-SA 4.0'
ROOT = Path('data/datasets')
ZIP = ROOT/'raw/include.zip'

def label_of(folder):
    value = re.sub(r'^(?:\d+|Ex)\.\s*','',folder)
    return canonical_label(value.replace('(','').replace(')',''))

def convert(a):
    if a.ndim!=3 or a.shape[1:]!=(75,3) or len(a)<12 or not np.isfinite(a).all():
        raise ValueError('invalid shape or nonfinite values')
    frames=[]
    for row in a:
        hands=[]
        for side,points in [('Left',row[33:54]),('Right',row[54:])]:
            if np.ptp(points[:,:2],axis=0).max()>1e-5:
                hands.append(dict(label=side,landmarks=points))
        frames.append(normalise_frame(dict(hands=hands,pose=row[:33])))
    return np.asarray(frames)

def download():
    ZIP.parent.mkdir(parents=True,exist_ok=True)
    if ZIP.exists(): return
    if shutil.disk_usage(ROOT).free < 2_000_000_000: raise RuntimeError('Need 2 GB free')
    tmp=ZIP.with_suffix('.part')
    urllib.request.urlretrieve(SOURCE.replace('/datasets/','/api/v1/datasets/download/'),tmp)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip(): raise ValueError('Corrupt archive')
    tmp.rename(ZIP)

def import_data(minimum):
    meta=ROOT/'metadata'
    meta.mkdir(exist_ok=True,parents=True)
    manifest=meta/'include.json'
    if manifest.exists(): raise RuntimeError('Already imported. See metadata/include.json')
    if any((ROOT/'samples').rglob('*.npz')): raise RuntimeError('Use a clean dataset directory before importing')
    seen=set()
    valid=defaultdict(list)
    rejected=[]
    with zipfile.ZipFile(ZIP) as z:
        print(len(z.namelist()),sum(i.file_size for i in z.infolist()),flush=True)
        for i,path in enumerate(sorted(z.namelist())):
            parts=path.split('/')
            try:
                label=label_of(parts[5])
                with z.open(path) as f: a=np.load(f,allow_pickle=False)
                digest=hashlib.sha256(a.tobytes()).hexdigest()
                if digest in seen: raise ValueError('duplicate')
                seen.add(digest)
                frames=convert(a)
                quality=float(np.maximum(frames[:,0],frames[:,64]).mean())
                if quality<.35: raise ValueError('insufficient hand visibility')
                valid[label].append((path,digest,frames,quality))
            except ValueError as exc: rejected.append([path,str(exc)])
            if i%500==0:print(i,flush=True)
    records=[]
    for label,examples in valid.items():
        if len(examples)<minimum or len({p.split('/')[5] for p,*_ in examples})>1:
            rejected.extend([p,'small or ambiguous class'] for p,*_ in examples)
            continue
        for path,digest,frames,quality in examples:
            rec=save_sample(ROOT,label=label,features=frames,signer_id='unknown',session_id='include',
                            source='INCLUDE',frames_per_second=30)
            records.append(dict(source=SOURCE,license=LICENSE,original_label=path.split('/')[5],
                category=path.split('/')[4],label=label,video_id=path,sha256=digest,signer_id=None,
                hand_fraction=quality,sample_id=rec['sample_id'],
                sample_path=f"samples/{label.replace(' ','_')}/{rec['sample_id']}.npz"))
    manifest.write_text(json.dumps(records,indent=1))
    (meta/'rejected.json').write_text(json.dumps(rejected))
    print(len(records),len(set(r['label'] for r in records)),Counter(r[1] for r in rejected))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--minimum',type=int,default=12)
    p.add_argument('--download-only',action='store_true')
    args=p.parse_args()
    download()
    if not args.download_only: import_data(args.minimum)
