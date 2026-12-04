import {useEffect,useState} from "react";
type Owner={name:string;robot:string;sequence:number;remaining:number};
export default function CommunicationManager(){
 const [owners,setOwners]=useState<Owner[]>([]); const [error,setError]=useState("");
 useEffect(()=>{let active=true; const refresh=async()=>{try{const r=await fetch("/api/v1/controllers");if(!r.ok)throw Error("Controller service unavailable");const data=await r.json();if(active){setOwners(data);setError("");}}catch(e){if(active)setError(String(e));}};void refresh();const timer=setInterval(refresh,1000);return()=>{active=false;clearInterval(timer);};},[]);
 return <details style={{position:"relative"}}><summary>Controllers ({owners.length})</summary><div style={{position:"absolute",right:0,top:"100%",zIndex:100,background:"#202733",padding:12,minWidth:260}}>{error||(!owners.length?"Manual authority available":"External authority")}{owners.map(o=><div key={o.robot}><p>{o.robot}: {o.name} · seq {o.sequence} · {o.remaining.toFixed(1)}s</p><button onClick={async()=>{if(!confirm("Revoke controller and hold robot?"))return;try{const r=await fetch(`/api/v1/controllers/revoke/${encodeURIComponent(o.robot)}`,{method:"POST"});if(!r.ok)throw Error("Revoke failed");}catch(e){setError(String(e));}}}>Revoke</button></div>)}</div></details>;
}
