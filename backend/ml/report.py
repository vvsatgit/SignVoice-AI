"""Re-evaluate the saved network and publish provenance and measured results."""
import json, time
from pathlib import Path
import numpy as np
from .dataset import load_samples, sequences_for_sample_ids
from .inference import ModelService, atomic_json
from .evaluate_model import compute_metrics

def main():
    base=Path('data/trained_models')
    root=Path('data/datasets')
    out=Path('reports/evaluation')
    out.mkdir(exist_ok=True,parents=True)
    (root/'splits').mkdir(exist_ok=True)
    meta=json.loads((base/'metadata.json').read_text())
    split={v:key for key in ('train','validation','test') for v in meta[key+'_sample_ids']}
    assert len(split)==sum(len(meta[key+'_sample_ids']) for key in ('train','validation','test'))
    atomic_json(root/'splits/current.json',split)
    manifest=root/'metadata/include.json'
    if manifest.exists():
        rows=json.loads(manifest.read_text())
        assert len(set(r['sha256'] for r in rows))==len(rows)==len(set(r['video_id'] for r in rows))
        for row in rows: row['split']=split.get(row['sample_id'])
        (out/'manifest.json').write_text(json.dumps(rows,indent=1))
    samples=load_samples(root)
    model=ModelService(base)
    status=model.status()
    assert status['trained'],status['message']
    labels=status['labels']
    report={}
    for key in ('validation','test'):
        X,y,missing=sequences_for_sample_ids(samples,meta[key+'_sample_ids'],label_to_index={s:i for i,s in enumerate(labels)},seq_len=meta['seq_len'])
        if missing: raise ValueError(missing)
        pred=model.predict_batch(X)
        metrics=compute_metrics(y,pred,labels)
        report[key]=metrics['accuracy']
        if key=='validation':
            for threshold in (.7,.8,.9,.95):
                mask=pred.max(axis=1)>=threshold
                report[str(threshold)]={'accepted':int(mask.sum()),'correct':int(((pred.argmax(axis=1)==y)&mask).sum())}
    atomic_json(base/'evaluation.json',metrics)
    model.predict(X[0])
    times=[]
    for x in X[:100]:
        start=time.perf_counter()
        model.predict(x)
        times.append((time.perf_counter()-start)*1000)
    report.update(p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),model_version=meta['trained_at'])
    atomic_json(out/'benchmark.json',report)
    print(report)
    targets=json.loads(Path('../frontend/src/targets.json').read_text())
    unavailable=sorted(set(targets)-set(labels))
    weak=[label for label,item in metrics['per_class'].items() if item['recall']<.75]
    history=json.loads((base/'training_history.json').read_text())['epochs']
    best=min(history,key=lambda r:r['val_loss'])
    lines=['# SignVoice evaluation',meta['trained_at'],'Recording split only. Signer identities are unavailable. No webcam claims.',
           str({k:meta[k] for k in ('epochs_completed','training_seconds','gpu_count')}),
           str({k:len(meta[k+'_sample_ids']) for k in ('train','validation','test')}),
           'Lowest validation loss epoch '+str(best),str(report),
           str({k:metrics[k] for k in ('accuracy','macro_precision','macro_recall','macro_f1')}),
           f'## Trained labels ({len(labels)})',', '.join(labels),
           f'## Requested labels without exact matches ({len(unavailable)} of {len(targets)})',', '.join(unavailable),
           '## Test recall below 75%',', '.join(weak),
           '## Per-class results','|Label|Samples|Test|Precision|Recall|F1|\n|---|---:|---:|---:|---:|---:|\n'+'\n'.join(
           f"|{k}|{meta['dataset']['classes'][k]}|{v['support']}|{v['precision']:.3f}|{v['recall']:.3f}|{v['f1_score']:.3f}|" for k,v in metrics['per_class'].items())]
    (out/'results.md').write_text('\n\n'.join(lines),encoding='utf8')

if __name__=='__main__': main()
