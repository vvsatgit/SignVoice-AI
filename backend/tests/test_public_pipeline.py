import numpy as np
import pytest
from ml.include import convert, label_of
from ml.sequence_recognizer import ContinuousSignRecognizer
from ml.landmarks import FEATURE_DIM

def test_normalize_archive_folders():
    assert label_of("42. T-Shirt")=="T SHIRT"
    assert label_of("46. you (plural)")!="YOU"
    assert label_of("Ex. Monsoon")=="MONSOON"

def test_archive_shape_and_missing_hand():
    a=np.zeros((20,75,3))
    a[:,34,0]=.5
    frames=convert(a)
    assert frames.shape==(20,FEATURE_DIM)
    assert frames[:,0].all() and not frames[:,64].any()
    with pytest.raises(ValueError):
        convert(a[:1])

def test_released_motion_consensus():
    r=ContinuousSignRecognizer()
    for _ in range(20): r.add_frame(np.ones(FEATURE_DIM))
    for _ in range(4): r.update(None,has_hands=False)
    assert len(r.short_segment())==20
    assert not r.finish_segment([[.99,.01],[.2,.8],[.98,.02]],["A","B"])
    assert not r.finish_segment([[.55,.45]]*3,["A","B"])
    assert r.finish_segment([[.89,.11]]*3,["A","B"])[0]=="A"
    r.update(None,has_hands=False)
    assert r.tokens==["A"] and r.buffer_fill==0

def test_empty_model_report_and_collection_filter(client):
    assert client.get('/api/model/report').json()=={}
    assert client.get('/api/dataset/stats?collection=include').json()['total_samples']==0
    assert client.get('/api/dataset/stats?collection=invalid').status_code==422

def test_public_manifest_if_installed():
    from pathlib import Path
    import json
    root=Path(__file__).resolve().parents[1]
    path=root/"reports/evaluation/manifest.json"
    if not path.exists(): pytest.skip("Optional dataset not installed")
    rows=json.loads(path.read_text())
    assert len(rows)==len({r["video_id"] for r in rows})==len({r["sha256"] for r in rows})
    assert len(rows)==len({r["sample_id"] for r in rows})
    labels={r["label"] for r in rows if r["split"]=="train"}
    assert all(r["label"] in labels for r in rows if r["split"] in ("validation","test"))

def test_public_source_filter(client):
    from helpers import make_frame
    response=client.post("/api/dataset/samples",json=dict(label="HELLO",frames=[make_frame("HELLO") for _ in range(20)]))
    assert response.status_code==201
    assert client.get("/api/dataset/stats?collection=local").json()["total_samples"]==1
    assert client.get("/api/dataset/stats?collection=include").json()["total_samples"]==0
    item=response.json()["sample"]
    assert len(client.get("/api/dataset/preview/"+item["sample_id"]).json()["frames"])==20
