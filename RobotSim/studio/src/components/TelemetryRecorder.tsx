import {useEffect,useRef,useState} from 'react';
import type {TelemetryMessage} from '../types/robotsim';
export default function TelemetryRecorder({sample}:{sample:TelemetryMessage|null}){
    const [recording,setRecording]=useState(false);
    const [count,setCount]=useState(0);
    const samples=useRef<TelemetryMessage[]>([]);
    useEffect(()=>{if(recording&&sample){if(samples.current.length>=18000){setRecording(false);return;}samples.current.push(sample);setCount(samples.current.length);}},[sample,recording]);
    function download(){const url=URL.createObjectURL(new Blob([JSON.stringify(samples.current)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='robotsim-telemetry.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
    return <details style={{position:'relative'}}><summary>Telemetry</summary><div style={{position:'absolute',right:0,zIndex:110,background:'#202733',padding:12,width:300}}><p>{count} / 18000 samples</p><button onClick={()=>{if(!recording){samples.current=[];setCount(0);}setRecording(!recording);}}>{recording?'Stop':'Record'}</button><button disabled={recording||!count} onClick={download}>Export JSON</button><pre style={{maxHeight:240,overflow:'auto'}}>{JSON.stringify(sample,null,2)}</pre></div></details>;
}
