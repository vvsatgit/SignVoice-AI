"""Exercise the local WebSocket with a held-out real INCLUDE take, without audio or history."""
import json, zipfile, sys
from pathlib import Path
import numpy as np
from websockets.sync.client import connect
from .include import ZIP

def main():
    label=' '.join(sys.argv[1:]).upper()
    manifest=json.loads(Path('reports/evaluation/manifest.json').read_text())
    row=next(r for r in manifest if r['split']=='test' and r['label']==label)
    with zipfile.ZipFile(ZIP) as z, z.open(row['video_id']) as f:
        frames=np.load(f,allow_pickle=False)
    with connect('ws://127.0.0.1:5173/ws/recognition',open_timeout=30) as ws:
        status=json.loads(ws.recv(timeout=30))
        assert label in status['labels']
        commits=[]
        def send(frame):
            ws.send(json.dumps({'type':'frame','frame':frame}))
            reply=json.loads(ws.recv(timeout=10))
            assert reply['type']=='prediction',reply
            if reply.get('committed_token'): commits.append(reply['committed_token'])
            return reply
        for a in frames[::2]:
            hands=[dict(label=side,landmarks=pts.tolist()) for side,pts in [('Left',a[33:54]),('Right',a[54:])] if np.ptp(pts[:,:2],axis=0).max()>1e-5]
            update=send(dict(hands=hands,pose=a[:33].tolist()))
        print(label,len(frames),update.get('prediction'),update['confidence'],commits)
        for i in range(32):
            reply=send({})
            if reply.get('model_error'): raise RuntimeError(reply['model_error'])
            if reply['sentence_complete']:
                print('completed',reply['completed_tokens'])
                break

if __name__=='__main__':main()
