import {useEffect, useState} from 'react';

async function request(path: string, data?: unknown) {
    const r = await fetch('/api/v1/workspaces'+path, data === undefined ? undefined : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    if (!r.ok) throw new Error(await r.text());
    return r.json();
}
export default function WorkspaceTools(){
    const [draft,setDraft]=useState('');
    const [name,setName]=useState('workspace');
    const [assets,setAssets]=useState<string[]>([]);
    const [saved,setSaved]=useState<string[]>([]);
    const [message,setMessage]=useState('');
    const [busy,setBusy]=useState(false);
    async function run(fn:()=>Promise<void>){setBusy(true);try{await fn();}catch(e){setMessage(String(e));}finally{setBusy(false);}}
    async function refresh(){setAssets(await request('/assets'));setSaved(await request(''));}
    useEffect(()=>{void run(refresh);},[]);
    return <details style={{position:'relative'}}><summary>Workspace</summary><div style={{position:'absolute',right:0,top:'100%',zIndex:110,background:'#202733',padding:12,width:480,maxWidth:'80vw'}}>
        <p>Offline scene configuration. Saved drafts require a server restart to activate.</p>
        <button disabled={busy} onClick={()=>void run(async()=>{setDraft(JSON.stringify(await request('/current'),null,2));setMessage('Current configuration loaded');})}>Load current</button>
        <select value="" onChange={e=>{const n=e.target.value;if(n)void run(async()=>{setName(n);setDraft(JSON.stringify(await request('/draft/'+encodeURIComponent(n)),null,2));});}}><option value="">Open saved draft</option>{saved.map(n=><option key={n}>{n}</option>)}</select>
        <textarea aria-label="Scene configuration JSON" value={draft} onChange={e=>setDraft(e.target.value)} style={{width:'100%',height:300,fontFamily:'monospace'}}/>
        <input aria-label="Workspace name" value={name} onChange={e=>setName(e.target.value)}/>
        <button disabled={busy} onClick={()=>void run(async()=>{await request('/validate',JSON.parse(draft));setMessage('Schema and model paths valid');})}>Validate</button>
        <button disabled={busy} onClick={()=>void run(async()=>{const result=await request('/draft/'+encodeURIComponent(name),JSON.parse(draft));setMessage('Saved '+result.path);await refresh();})}>Save draft</button>
        <details><summary>Robot XML catalog ({assets.length})</summary><div style={{maxHeight:140,overflow:'auto'}}>{assets.map(a=><div key={a}>{a}</div>)}</div></details>
        <p role="status" style={{overflowWrap:'anywhere'}}>{message}</p>
    </div></details>;
}
