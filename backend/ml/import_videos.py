"""Stage consented, one-sign-per-file ISL videos with a reviewed CSV manifest."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from .collect_data import _create_landmarkers, extract_frame
from .dataset import canonical_label, save_sample
from .landmarks import normalise_frame

def extract(path):
    import cv2
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise ValueError('Cannot open video')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps<=0: raise ValueError('Missing frame rate')
    mp,*tasks=_create_landmarkers(Path('../frontend/public/models').resolve())
    frames=[]
    sharpness=[]
    i=0
    try:
        while True:
            ok,bgr=cap.read()
            if not ok:break
            ms=round(i*1000/fps)
            i+=1
            if ms < len(frames)*1000/12:continue
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            sharpness.append(cv2.Laplacian(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),cv2.CV_64F).var())
            image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            raw=extract_frame(mp,*(task.detect_for_video(image,ms) for task in tasks))
            if len(raw['pose'])>16 and raw['hands']:
                wrists=np.array(raw['pose'])[15:17,:2]
                hands=raw['hands']
                d=np.linalg.norm(np.array([h['landmarks'][0][:2] for h in hands])[:,None]-wrists,axis=-1)
                left=d[0,0]+(d[1,1] if len(hands)>1 else 0)
                right=d[0,1]+(d[1,0] if len(hands)>1 else 0)
                if abs(left-right)>.025 and min(left,right)<.18*len(hands):
                    for j,h in enumerate(hands):
                        h['label']=('Left','Right')[j if left<right else 1-j]
            frames.append(normalise_frame(raw))
            if len(frames)>300: raise ValueError('Trim to one sign')
    finally:
        cap.release()
        for task in tasks:task.close()
    if len(frames)<8:raise ValueError('Too few frames')
    return np.stack(frames),i*1000/fps,float(np.median(sharpness))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('csv',type=Path)
    parser.add_argument('--output',type=Path,default=Path('data/staged'))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    log=args.output/'videos.jsonl'
    rows=[json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    seen={r['sha256'] for r in rows}
    ids={(r['source'],r['video_id']) for r in rows}
    with args.csv.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if any(not row[k].strip() for k in ('path','source','license','video_id','label','signer_id')):
                raise ValueError('Incomplete provenance')
            label=canonical_label(row['label'])
            path=args.csv.parent / row['path']
            with path.open('rb') as src:digest=hashlib.file_digest(src,'sha256').hexdigest()
            key=row['source'],row['video_id']
            if key in ids or digest in seen:
                print('Skipped duplicate',key)
                continue
            frames,duration,sharpness=extract(path)
            result=save_sample(args.output,label=label,features=frames,signer_id=row['signer_id'],
                               session_id='video-'+digest[:24],duration_ms=duration,
                               frames_per_second=len(frames)*1000/duration,source=row['source'])
            with log.open('a',encoding='utf8') as out:
                print(json.dumps(dict(row,normalized=label,sha256=digest,sample_id=result['sample_id'],
                      sharpness=sharpness,hand_fraction=float(frames[:,[0,64]].max(axis=1).mean()))),file=out)
            seen.add(digest)
            ids.add(key)

if __name__=='__main__':main()
