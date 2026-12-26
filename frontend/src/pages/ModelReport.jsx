import {useState,useEffect,useRef} from 'react';
import {useApp} from '../context/AppContext';
import {api} from '../services/api';
import TrainingPanel from '../components/TrainingPanel';

const pct=v=>v==null?'Not evaluated':(100*v).toFixed(2)+'%';

function Curve({rows,field}) {
  const max=Math.max(1,...rows.flatMap(r=>[r[field],r['val_'+field]]));
  const line=k=>rows.map((r,i)=>[8+304*i/Math.max(1,rows.length-1),142-130*r[k]/max].join(',')).join(' ');
  return <figure><strong>{field==='loss'?'Loss':'Accuracy'}</strong> · {rows.length} epochs
    <svg role="img" aria-label={field+' by epoch'} viewBox="0 0 320 150">
      {[12,77,142].map(y=><path key={y} d={'M8 '+y+'h304'} stroke="var(--border)"/>)}
      <polyline points={line(field)} stroke="#a66aff" strokeWidth="2" fill="none"/>
      <polyline points={line('val_'+field)} stroke="#f5b942" strokeWidth="2" fill="none"/>
    </svg><small>Purple training · Amber validation · 0 to {max.toFixed(2)}</small></figure>
}

function Matrix({data}){
  const ref=useRef();
  const [hint,setHint]=useState('Rows are true signs. Columns are predictions.');
  const n=data.labels.length;
  useEffect(()=>{
    const ctx=ref.current.getContext('2d');
    data.confusion_matrix.forEach((row,y)=>{
      const total=row.reduce((a,b)=>a+b,0);
      row.forEach((count,x)=>{
        if(!count)return;
        ctx.globalAlpha=.3+.7*count/Math.max(1,total);
        ctx.fillStyle=x===y?'#a66aff':'#f5b942';
        ctx.fillRect(x*3,y*3,3,3);
      });
    });
  },[data]);
  return <figure><strong>Confusion matrix</strong><canvas ref={ref} width={n*3} height={n*3}
    onPointerMove={e=>{const b=e.currentTarget.getBoundingClientRect(),x=Math.floor(n*(e.clientX-b.left)/b.width),y=Math.floor(n*(e.clientY-b.top)/b.height);
      if(data.labels[x] && data.labels[y])setHint(data.labels[y]+' → '+data.labels[x]+' · '+data.confusion_matrix[y][x]);}}
    aria-label="Purple diagonal is correct. Amber marks errors."/><small>{hint}</small></figure>
}

export default function ModelReport(){
  const {modelStatus:model}=useApp();
  const [data,setData]=useState({});
  const [error,setError]=useState('');
  useEffect(()=>{api.report().then(setData).catch(e=>setError(e.message))},[model?.trained_at]);
  const m=data.metrics,counts=model?.metadata?.dataset?.classes||{};
  const max=Math.max(1,...Object.values(counts));
  return <main className="page-stack"><h1>Model & evaluation</h1>
    <TrainingPanel/>
    <section className="card report">
      <h2>{m?'Held-out recordings':'Not evaluated'}</h2>
      {error && <p role="alert">{error}</p>}
      {m && <>
        <small>Active checkpoint · {model?.trained_at} · {model?.metadata?.split?.method} · Webcam accuracy unverified</small>
        <div className="coverage">{['accuracy','macro_precision','macro_recall','macro_f1'].map(k=><div key={k}><small>{k.replace('_',' ')}</small><strong>{pct(m[k])}</strong></div>)}</div>
        <div className="plots">{data.history?.epochs && ['accuracy','loss'].map(field=><Curve key={field} field={field} rows={data.history.epochs}/>)}</div>
        <div className="plots"><Matrix data={m}/>
          <div><h3>Recordings and recall</h3><small>Lowest test recall first · {m.num_samples} test recordings</small>
          <div className="report-list" tabIndex={0}><table><thead><tr><th>Sign</th><th>All samples</th><th>Recall</th></tr></thead>
          <tbody>{Object.entries(m.per_class).sort((a,b)=>a[1].recall-b[1].recall).map(([label,r])=>
            <tr key={label}><td>{label}</td><td><meter max={max} value={counts[label]||0}/> {counts[label]}</td><td><meter value={r.recall}/> {pct(r.recall)}</td></tr>)}</tbody></table></div></div></div>
      </>}
    </section></main>
}
