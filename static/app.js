'use strict';
const $=id=>document.getElementById(id);
const state={mode:'simulate',result:null,hitItems:[],maxRange:60};
const IUCN_COLORS={CR:'#991B1B',EN:'#EF4444',VU:'#F97316',NT:'#FFE600',DD:'#9CA3AF','-':'#FFFFFF'};
const canvas=$('radar'),ctx=canvas.getContext('2d'),tip=$('radar-tooltip');
const num=(v,d=1)=>Number.isFinite(Number(v))?Number(v).toFixed(d):'—';
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>c==='&'?'&':c==='<'?'<':c==='>'?'>':c==='"'?'"':String.fromCharCode(39));
function toast(text){const el=$('toast');el.textContent=text;el.hidden=false;clearTimeout(el.timer);el.timer=setTimeout(()=>el.hidden=true,3500)}
function setError(text){$('form-error').textContent=text||''}
function modeValue(){return document.querySelector('input[name="medium"]:checked').value}
function filters(){return Object.fromEntries([...document.querySelectorAll('[data-taxon]')].map(x=>[x.dataset.taxon,x.checked]))}
function updateOutputs(){
 $('target-bearing-out').textContent=$('target-bearing').value+'°';$('target-distance-out').textContent=$('target-distance').value+' m';
 $('threat-bearing-out').textContent=$('threat-bearing').value+'°';$('threat-distance-out').textContent=$('threat-distance').value+' m';
 $('noise-level-out').textContent=Number($('noise-level').value).toFixed(2);$('confidence-out').textContent=Math.round($('confidence').value*100)+'%';$('week-out').textContent=$('week').value;
}
document.querySelectorAll('input,select').forEach(el=>el.addEventListener('input',updateOutputs));updateOutputs();
document.querySelectorAll('.mode-btn').forEach(btn=>btn.addEventListener('click',()=>{
 state.mode=btn.dataset.mode;document.querySelectorAll('.mode-btn').forEach(b=>{b.classList.toggle('active',b===btn);b.setAttribute('aria-selected',b===btn)});
 $('sim-settings').hidden=state.mode!=='simulate';$('upload-settings').hidden=state.mode!=='upload';$('mode-badge').textContent=state.mode==='simulate'?'SIMULATION':'UPLOAD';$('run-btn').innerHTML=state.mode==='simulate'?'<span>▶</span> RUN DETECTION':'<span>▲</span> ANALYZE WAV';setError('');
}));
$('inject-threat').addEventListener('change',e=>$('threat-settings').hidden=!e.target.checked);
$('use-gps').addEventListener('change',e=>{if(!e.target.checked)$('use-week').checked=false});
$('use-week').addEventListener('change',e=>$('week').disabled=!e.target.checked);
$('audio-file').addEventListener('change',e=>{const f=e.target.files[0];$('audio-preview').hidden=!f;if(f){$('file-name').textContent=f.name;$('audio-player').src=URL.createObjectURL(f)}});
$('reset-btn').addEventListener('click',async()=>{try{const r=await fetch('/api/reset-tracker',{method:'POST'});if(!r.ok)throw new Error();toast('Kalman tracker reset') }catch(e){toast('Tracker reset failed')}});
async function api(url,options){const r=await fetch(url,options);let data;try{data=await r.json()}catch(_){data={}}if(!r.ok)throw new Error(data.detail||data.message||`Request failed (${r.status})`);return data}
$('run-btn').addEventListener('click',async()=>{
 setError('');const file=$('audio-file').files[0];if(state.mode==='upload'&&!file){setError('Choose a WAV recording before running detection.');return}
 $('loading').hidden=false;$('run-btn').disabled=true;
 try{
  let data;
  if(state.mode==='simulate'){
   const body={medium:modeValue(),taxon_filters:filters(),target_bearing:+$('target-bearing').value,target_distance:+$('target-distance').value,inject_threat:$('inject-threat').checked,threat_bearing:+$('threat-bearing').value,threat_distance:+$('threat-distance').value,noise_level:+$('noise-level').value,call_type:$('call-type').value};
   data=await api('/api/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  }else{
   const fd=new FormData();fd.append('file',file);fd.append('medium',modeValue());fd.append('use_gps',$('use-gps').checked);fd.append('lat',$('lat').value);fd.append('lon',$('lon').value);fd.append('use_week',$('use-week').checked);fd.append('week',$('week').value);fd.append('confidence_threshold',$('confidence').value);fd.append('taxon_filters',JSON.stringify(filters()));
   data=await api('/api/upload',{method:'POST',body:fd});
  }
  state.result=data;renderResult(data);toast(data.message||'Detection complete');
 }catch(e){setError(e.message||'Detection failed. Check the API and try again.');toast('Detection failed')}
 finally{$('loading').hidden=true;$('run-btn').disabled=false}
});

function renderResult(data){
 const m=data.metrics||{};$('m-true-bearing').textContent=Number.isFinite(m.true_bearing)?num(m.true_bearing)+'°':'—';$('m-est-bearing').textContent=Number.isFinite(m.est_bearing)?num(m.est_bearing)+'°':'—';$('m-bearing-error').textContent=Number.isFinite(m.bearing_error)?num(m.bearing_error,3)+'°':'—';$('m-true-distance').textContent=Number.isFinite(m.true_distance)?num(m.true_distance,2)+' m':'—';$('m-est-distance').textContent=Number.isFinite(m.est_distance)?num(m.est_distance,2)+' m':'—';$('m-distance-error').textContent=Number.isFinite(m.distance_error)?num(m.distance_error,3)+' m':'—';$('m-smoothed').textContent=Number.isFinite(m.smoothed_bearing)?num(m.smoothed_bearing,2)+'°':'—';
 const speed=m.speed_of_sound||(modeValue()==='water'?1480:343);$('m-sound-speed').textContent=num(speed,0)+' m/s';const prox=data.mono_proximity;$('proximity-panel').hidden=!prox;if(prox){$('p-proximity').textContent=prox.proximity||'—';$('p-drr').textContent=num(prox.drr_db,2)+' dB';$('p-rolloff').textContent=num(prox.rolloff_freq,0)+' Hz'}
 const rec=$('recording-info');if(data.recording){rec.hidden=false;rec.textContent=`${data.mode||'ANALYSIS'} · ${data.recording.n_channels} CH · ${num(data.recording.fs,0)} HZ · ${num(data.recording.duration_sec,2)} S · ${num(data.recording.speed_of_sound,0)} M/S`}else rec.hidden=true;
 const rows=Array.isArray(data.detection_rows)?data.detection_rows:[];renderTable(rows);const ranges=[60,...(data.species_events||[]).map(e=>Number(e.distance)||0),...(data.threat_events||[]).map(e=>Number(e.distance)||0),data.max_range||0];state.maxRange=Math.max(...ranges.map(Number).filter(Number.isFinite))+10;drawRadar(data);
}
function renderTable(rows){const body=$('detection-body'),head=$('detection-head');$('event-count').textContent=rows.length+' EVENT'+(rows.length===1?'':'S');$('table-title').textContent=state.mode==='upload'?'RECORDING DETECTION LOG':'DETECTION LOG';if(!rows.length){head.innerHTML='';body.innerHTML='<tr><td class="empty">No detections matched the active filters and threshold.</td></tr>';return}const keys=[...new Set(rows.flatMap(r=>Object.keys(r||{})))];head.innerHTML='<tr>'+keys.map(k=>`<th>${esc(k.replaceAll('_',' ').toUpperCase())}</th>`).join('')+'</tr>';body.innerHTML=rows.map(r=>'<tr>'+keys.map(k=>`<td>${esc(r?.[k]??'—')}</td>`).join('')+'</tr>').join('')}
function polarPoint(bearing,distance){const a=(bearing*Math.PI)/180;return{x:canvas.width/2+Math.sin(a)*distance,y:canvas.height/2-Math.cos(a)*distance}}
function drawRadar(data){const w=canvas.width,h=canvas.height,cx=w/2,cy=h/2,outer=Math.min(w,h)*.42,radius=outer;ctx.clearRect(0,0,w,h);ctx.fillStyle='#FFFFFF';ctx.fillRect(0,0,w,h);state.hitItems=[];const max=Math.max(1,state.maxRange);ctx.strokeStyle='#000000';ctx.lineWidth=4;ctx.strokeRect(cx-radius,cy-radius,radius*2,radius*2);
 const rings=4;ctx.font='700 11px JetBrains Mono';ctx.textAlign='left';ctx.textBaseline='middle';for(let i=1;i<=rings;i++){const r=radius*i/rings;ctx.strokeStyle=i===rings?'#000000':'#00000044';ctx.lineWidth=i===rings?3:1;ctx.beginPath();ctx.arc(cx,cy,r,0,Math.PI*2);ctx.stroke();ctx.fillStyle='#667069';ctx.fillText(num(max*i/rings,0)+' m',cx+6,cy-r+3)}
  ctx.strokeStyle='rgba(56,189,248,.20)';ctx.lineWidth=8;ctx.beginPath();ctx.arc(cx,cy,radius*.72,0,Math.PI*2);ctx.stroke();
 const labels=[[0,'N'],[45,'NE'],[90,'E'],[135,'SE'],[180,'S'],[225,'SW'],[270,'W'],[315,'NW']];ctx.fillStyle='#000000';ctx.textAlign='center';for(const [deg,label] of labels){const p=polarPoint(deg,radius+24);ctx.fillText(label,p.x,p.y)}ctx.save();ctx.translate(cx,cy);ctx.strokeStyle='#A3E635';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(0,-radius);ctx.lineTo(0,radius);ctx.moveTo(-radius,0);ctx.lineTo(radius,0);ctx.stroke();ctx.restore();
 const sensors=data.sensor_positions||[[0,0],[30,0],[30,30],[0,30]];sensors.forEach(p=>{const x=cx-radius+(p[0]/30)*radius*2,y=cy+radius-(p[1]/30)*radius*2;ctx.fillStyle='#38BDF8';ctx.strokeStyle='#000000';ctx.lineWidth=3;ctx.fillRect(x-7,y-7,14,14);ctx.strokeRect(x-7,y-7,14,14)});
 (data.true_targets||[]).forEach(t=>{const dx=t.x-15,dy=t.y-15,dist=Math.hypot(dx,dy),bearing=(Math.atan2(dx,dy)*180/Math.PI+360)%360;const p=polarPoint(bearing,Math.min(dist/max,1)*radius);drawDiamond(p.x,p.y);state.hitItems.push({x:p.x,y:p.y,text:`TRUE TARGET\n${t.label||'Unknown'}\nBearing ${num(bearing)}° · ${num(dist,2)} m`})});
 (data.species_events||[]).forEach(e=>{const p=polarPoint(e.bearing||0,Math.min((e.distance||0)/max,1)*radius);drawSpecies(p.x,p.y,e.iucn_category,e.taxon_class);state.hitItems.push({x:p.x,y:p.y,text:`${e.common_name||'Species'}\n${e.scientific_name||''}\n${e.iucn_category||'DD'} · ${num(e.confidence*100,0)}% confidence\nBearing ${num(e.bearing)}° · ${num(e.distance,2)} m`})});
 (data.threat_events||[]).forEach(e=>{const p=polarPoint(e.bearing||0,Math.min((e.distance||0)/max,1)*radius);drawThreat(p.x,p.y);state.hitItems.push({x:p.x,y:p.y,text:`${e.common_name||'Anthropogenic threat'}\nTHREAT · ${num(e.confidence*100,0)}% confidence\nBearing ${num(e.bearing)}° · ${num(e.distance,2)} m`})});}
function drawDiamond(x,y){ctx.save();ctx.translate(x,y);ctx.rotate(Math.PI/4);ctx.fillStyle='#A3E635';ctx.strokeStyle='#000000';ctx.lineWidth=3;ctx.fillRect(-8,-8,16,16);ctx.strokeRect(-8,-8,16,16);ctx.restore()}
function drawSpecies(x,y,iucn,taxon){const color=IUCN_COLORS[iucn]||IUCN_COLORS.DD;ctx.beginPath();ctx.arc(x,y,12,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='#000000';ctx.lineWidth=3;ctx.stroke();ctx.fillStyle='#000000';ctx.font='900 9px Archivo';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(String(taxon||'UNK').slice(0,3),x,y)}
function drawThreat(x,y){ctx.strokeStyle='#111';ctx.lineWidth=5;ctx.beginPath();ctx.moveTo(x-10,y-10);ctx.lineTo(x+10,y+10);ctx.moveTo(x+10,y-10);ctx.lineTo(x-10,y+10);ctx.stroke()}
canvas.addEventListener('mousemove',e=>{const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)*canvas.width/r.width,y=(e.clientY-r.top)*canvas.height/r.height;let hit=null,dist=15;for(const item of state.hitItems){const d=Math.hypot(item.x-x,item.y-y);if(d<dist){hit=item;dist=d}}if(hit){tip.textContent=hit.text;tip.hidden=false;const wrap=canvas.parentElement.getBoundingClientRect();tip.style.left=Math.min(e.clientX-wrap.left+14,wrap.width-270)+'px';tip.style.top=Math.max(5,e.clientY-wrap.top-35)+'px'}else tip.hidden=true});canvas.addEventListener('mouseleave',()=>tip.hidden=true);
drawRadar({sensor_positions:[[0,0],[30,0],[30,30],[0,30]],true_targets:[],species_events:[],threat_events:[]});

