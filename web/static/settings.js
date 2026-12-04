'use strict';
const $=id=>document.getElementById(id);
const fields=['backend','method','interface','host_ip','robot_ip','prefix','ros_hostname','auto_reconnect'];
const portNames={dashboard:'Dashboard HTTP',viewer:'Legacy viewer (saved only)',robotsim_api:'RobotSim HTTP API',robotsim_udp:'RobotSim UDP',ros_master:'Robot ROS master',pose:'Pose UDP',command:'Joint command UDP',feedback:'Feedback UDP',evaluation:'Evaluation UDP'};
for(const [k,v] of Object.entries(portNames)){const l=document.createElement('label'),i=document.createElement('input');l.textContent=v;i.id='port_'+k;i.type='number';i.min=1;i.max=65535;l.append(i);$('ports').append(l)}
let saved={},busy=false;
async function api(path,data){const r=await fetch(path,data===undefined?{signal:AbortSignal.timeout(20000)}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data),signal:AbortSignal.timeout(22000)});const j=await r.json();if(!r.ok)throw Error(j.error||r.status);return j}
function form(){const p={};for(const k of fields){const e=$(k);p[k]=e.type==='checkbox'?e.checked:e.type==='number'?Number(e.value):e.value.trim()}p.ports=Object.fromEntries(Object.keys(portNames).map(k=>[k,Number($('port_'+k).value)]));return p}
function load(name,p){$('name').value=name;for(const k of fields){const e=$(k);if(e.type==='checkbox')e.checked=!!p[k];else e.value=p[k]??''}for(const k of Object.keys(portNames))$('port_'+k).value=p.ports?.[k]??''}
function update(d){saved=d.profiles;$('profiles').replaceChildren();for(const k of Object.keys(saved)){const o=document.createElement('option');o.value=o.textContent=k;$('profiles').append(o)}$('profiles').value=d.selected;load(d.selected,saved[d.selected])}
function action(fn){return async()=>{try{$('message').textContent='Working…';await fn();$('message').textContent='Completed'}catch(e){$('message').textContent=e.message}}}
function download(name,data,mime){const url=URL.createObjectURL(new Blob([data],{type:mime}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
$('profiles').onchange=()=>load($('profiles').value,saved[$('profiles').value]);
$('save').onclick=action(async()=>update(await api('/api/profiles',{name:$('name').value,profile:form()})));
$('export').onclick=action(async()=>download('baxter-profile.json',JSON.stringify({name:$('name').value,profile:form()},null,2),'application/json'));
$('import').onchange=action(async()=>{const f=$('import').files[0];if(!f||f.size>16384)throw Error('Choose a small profile JSON');const d=JSON.parse(await f.text());update(await api('/api/profiles',d))});
$('env').onclick=action(async()=>download('baxter-deployment.env',(await api('/api/deployment',{profile:form()})).env,'text/plain'));
async function net(op,data={}){return api('/api/network/'+op,data)}
function show(id,x){$(id).textContent=JSON.stringify(x,null,2)}
$('discover').onclick=action(async()=>{const d=await net('inventory');for(const [id,values] of [['interfaces',d.interfaces.map(i=>i.ifname)],['neighbors',d.neighbors.map(i=>i.dst)]]){$(id).replaceChildren();for(const v of values){const o=document.createElement('option');o.value=v;$(id).append(o)}}show('network',d)});
async function probe(){if(busy)return;busy=true;try{const d=await net('probe',{profile:form()});show('network',d);if($('method').value==='auto'&&d.route?.[0]){if(!$('interface').value)$('interface').value=d.route[0].dev||'';if(!$('host_ip').value)$('host_ip').value=d.route[0].prefsrc||''}}catch(e){$('network').textContent=e.message;throw e}finally{busy=false}}
$('probe').onclick=action(probe);
$('apply').onclick=action(async()=>{if(!$('approve').checked)throw Error('Explicit approval required');show('tx',await net('apply',{profile:form()}));$('approve').checked=false});
for(const op of ['confirm','rollback','transaction'])$(op).onclick=action(async()=>show('tx',await net(op)));
setInterval(()=>{if($('auto_reconnect').checked&&$('robot_ip').value&&!document.hidden)probe().catch(()=>{})},5000);
setInterval(()=>{if(!document.hidden&&$('tx').textContent!=='No transaction queried.')net('transaction').then(d=>show('tx',d)).catch(()=>{})},3000);
action(async()=>update(await api('/api/profiles')))();
