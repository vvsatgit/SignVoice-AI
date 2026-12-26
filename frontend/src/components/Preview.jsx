import {useState} from 'react';
import {HAND_CONNECTIONS} from '../services/mediapipe';
export default function Preview({data,close}){
 const [index,seek]=useState(Math.floor(data.frames.length/2));
 const frame=data.frames[index];
 return <div className="report"><strong>{data.label} · Normalized hand shapes · {index+1}/{data.frames.length}</strong>
 <svg viewBox="0 0 400 180" style={{maxWidth:460}} aria-label="Recorded finger positions">{[0,64].map((offset,i)=>{
 const xy=k=>[100+i*200+75*frame[offset+1+k*3],90+75*frame[offset+2+k*3]];
 return frame[offset]?<g key={offset} stroke="var(--accent-light)" strokeWidth={3}>{HAND_CONNECTIONS.map(([a,b])=><line key={a+"-"+b} x1={xy(a)[0]} y1={xy(a)[1]} x2={xy(b)[0]} y2={xy(b)[1]}/>)}</g>:null;
 })}</svg><input type="range" aria-label="Recording frame" min={0} max={data.frames.length-1} value={index} onChange={e=>seek(+e.target.value)}/><button className="btn btn-secondary" onClick={close}>Close preview</button></div>
}
