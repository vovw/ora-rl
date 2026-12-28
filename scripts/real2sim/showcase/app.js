"use strict";
const $=id=>document.getElementById(id), models=['base','update6'], labels=['Base Ora','SpongeRL'];
const fmt=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
const state={sim:[],real:[]};
let mode='sim',index=0,row,run=0,playing=false,leader,time=0,max=60,turns=[[],[]],active=[null,null];
$('play').disabled=true;
const videos=models.map((m,i)=>{
 const col=document.createElement('article');
 col.innerHTML='<div class="title"><h3>'+labels[i]+'</h3><span class="outcome"></span></div><div class="frame"><video playsinline muted preload="metadata" aria-label="'+labels[i]+'"></video><span class="live"></span></div><div class="files row"><span></span><a download>MP4 ↓</a></div>';
 $('players').append(col);
 col.querySelector('.frame').onclick=toggle;
 const v=col.querySelector('video');v.muted=true;
 v.onerror=()=>{$('error').textContent='Video unavailable. Try reloading or use the MP4 download.'};
 return v;
});
function icon(){
 $('play').innerHTML='<svg viewBox="0 0 20 20"><path d="'+(playing?'M4 3H8V17H4ZM12 3H16V17H12Z':'M5 2L18 10L5 18Z')+'"/></svg>';
 $('play').setAttribute('aria-label',playing?'Pause both videos':'Play both videos');
}
function pause(){if($('error').textContent==='Loading both videos…')$('error').textContent='';playing=false;videos.forEach(v=>v.pause());icon()}
function seek(t){
 time=Math.min(max,Math.max(0,t));
 videos.forEach((v,i)=>{v.currentTime=Math.min(time,Math.max(0,row[models[i]].duration-.02))});
 update();
}
function toggle(){
 if(!row)return;
 if(playing){pause();return}
 if(time>=max-.05)seek(0);
 playing=true;icon();$('error').textContent='';
 syncPlay();
}
function syncPlay(){
 if(!playing)return;
 const pending=videos.filter((v,i)=>time<row[models[i]].duration-.015);
 if(!pending.length){pause();return}
 if(pending.some(v=>v.readyState<3)){
  pending.forEach(v=>{if(!v.paused)v.pause();v.preload='auto'});
  $('error').textContent='Loading both videos…';
  return;
 }
 $('error').textContent='';
 const current=run;
 for(const v of pending){
  v.playbackRate=Number($('speed').value);
  if(v.paused)v.play().catch(e=>{
   if(current===run&&playing&&e.name!=='AbortError'){pause();$('error').textContent='Playback paused. Press play to retry.'}
  });
 }
}
function update(){
 $('clock').textContent=fmt(time)+' / '+fmt(max);
 $('seek').value=time;
 videos.forEach((v,i)=>{
  const r=row[models[i]],el=v.nextElementSibling;
  const end=time>=r.duration-.04;
  if(mode==='sim'){
   const p=r.progress.findLast(x=>x[0]<=time+.001)||r.progress[0];
   el.textContent=p[1]+'/'+row.total+' inside · '+p[2].toFixed(2)+(end?' · End':'');
  } else {el.textContent=end?'End':fmt(time)}
  const current=turns[i].findLast(t=>t.sec<=time+.001);
  if(current!==active[i]){
   active[i]?.button.classList.remove('active');active[i]=current;
   if(current){
    const b=current.button,box=b.parentElement;
    b.classList.add('active');
    box.scrollTop+=b.getBoundingClientRect().top-box.getBoundingClientRect().top;
   }
  }
 });
}
setInterval(()=>{
 if(!playing)return;
 if(leader.ended){pause();seek(max);return}
 syncPlay();
 if(!playing||leader.paused)return;
 time=Math.min(leader.currentTime,max);
 if(leader.ended||time>=max-.01){pause();seek(max);return}
 videos.forEach((v,i)=>{
  if(v!==leader&&v.readyState>=2&&time<row[models[i]].duration-.08&&Math.abs(v.currentTime-time)>.2)v.currentTime=time;
 });
 update();
},100);
function path(m){return 'media/'+mode+'/'+m+'-'+row.id}
async function trace(m,i,token){
 const box=document.createElement('article'),head=document.createElement('div'),body=document.createElement('div');
 head.className='files row';body.className='transcript';
 const url=path(m)+'.jsonl';
 head.innerHTML='<b>'+labels[i]+' · '+row[m].text_turns+' turns</b><a href="'+url+'" download>Raw JSONL ↓</a>';
 body.textContent='Loading…';box.append(head,body);$('logs').append(box);
 try{
  const response=await fetch(url);
  if(!response.ok)throw Error(response.status);
  const lines=(await response.text()).trim().split('\n').map(l=>JSON.parse(l));
  if(token!==run)return;
  body.replaceChildren();
  for(const line of lines)for(const turn of line.turns){
   const text=turn.text.replace(/<\/?think>/gi,' ').replace(/`?\{[^{}]*"bbox_2d"[^{}]*\}`?/g,'').replace(/\s+/g,' ').replace(/ +([.,])/g,'$1').trim();
   if(!text)continue;
   const button=document.createElement('button'),sec=line.sim_seconds,stamp=document.createElement('time');
   button.className='turn';stamp.textContent=fmt(sec);button.append(stamp,document.createTextNode(text));
   button.onclick=()=>{pause();seek(sec)};
   body.append(button);turns[i].push({sec,button});
  }
  if(!body.children.length)body.textContent='No text emitted during this episode.';
  update();
 } catch(e){body.textContent='Could not load the transcript. Open the JSONL file above.'}
}
const score=r=>mode==='sim'?r.count:Number(r.success);
function grid(){
 const filter=$('filter').value;
 $('grid').replaceChildren();
 for(const [i,item] of state[mode].entries()){
  const delta=score(item.update6)-score(item.base);
  if(filter!=='all'&&filter!==(delta>0?'update6':delta<0?'base':'tie'))continue;
  const b=document.createElement('button');b.className='tile';b.setAttribute('aria-current',String(index===i));
  const summary=models.map(m=>mode==='sim'?item[m].count+'/'+item.total:item[m].success?'Yes':'No');
  b.innerHTML='<strong>'+(mode==='sim'?item.id:'Trial '+item.id)+'</strong><span>'+summary.join(' &nbsp; / &nbsp; ')+'</span>';
  b.onclick=()=>{select(i);$('players').scrollIntoView({block:'center'})};
  $('grid').append(b);
 }
 if(!$('grid').children.length)$('grid').textContent='No pairs in this group.';
}
function select(i){
 run++;pause();time=0;index=(i+state[mode].length)%state[mode].length;row=state[mode][index];
 $('error').textContent='';$('pick').value=index;
 const sim=mode==='sim';
 const previousHash='#'+mode+'-'+row.id;
 if(location.hash!==previousHash)history.replaceState(null,'',previousHash);
 $('layout').textContent=row.total+' balls · '+row.left+' left, '+row.right+' right';
 $('note').textContent=sim?'Seed '+row.seed+' · Same starting poses. Scores show balls inside and current reward.':'Operator labels · Similar hand-set layouts. A shorter recording holds its final frame. Hardware trials have no text traces.';
 $('traces').hidden=!sim;$('logs').replaceChildren();turns=[[],[]];active=[null,null];
 max=Math.max(...models.map(m=>row[m].duration));$('seek').max=max;
 videos.forEach((v,k)=>{
  const m=models[k],r=row[m],col=v.closest('article'),status=col.querySelector('.outcome');
  status.textContent=sim?r.count+'/'+row.total+' placed'+(r.success?' ✓':''):r.success?'Success ✓':'Incomplete';
  status.classList.toggle('win',r.success);
  const end=sim?({time_limit:'Time limit',arm_clearance:'Clearance stop',policy_done:'Policy finished',success:'Completed',stationary_hold:'Stationary'}[r.stop]||r.stop):r.manual?'Manual stop':'Time limit';
  col.querySelector('.files span').textContent=end+' · '+r.duration.toFixed(1)+' s';
  v.preload='metadata';v.poster=path(m)+'.jpg';v.src=path(m)+'.mp4';v.load();
  col.querySelector('a').href=v.src;
  if(r.duration===max)leader=v;
  if(sim)trace(m,k,run);
 });
 update();grid();
}
function change(next,i=0){
 mode=next;
 for(const key of Object.keys(state))$(key).setAttribute('aria-pressed',String(key===mode));
 const sim=mode==='sim';
 $('pick').replaceChildren(...state[mode].map((r,j)=>new Option((sim?'Scene ':'Trial ')+r.id,j)));
 $('gridTitle').textContent=sim?'All 30 scenes':'All five trials';
 $('key').textContent=sim?'Final balls placed, base Ora first and SpongeRL second.':'Operator-labeled success, base Ora first and SpongeRL second.';
 $('filter').replaceChildren(...['All pairs','Base Ora ahead','SpongeRL ahead','Ties'].map((t,j)=>new Option(t,['all','base','update6','tie'][j])));
 select(i);
}
$('play').onclick=toggle;$('seek').oninput=e=>{pause();seek(+e.target.value)};
$('speed').onchange=e=>videos.forEach(v=>v.playbackRate=+e.target.value);
$('cam').onchange=e=>$('players').dataset.cam=e.target.value;
$('how').onclick=e=>{e.preventDefault();$('method').open=true;$('method').scrollIntoView()};
$('filter').onchange=grid;
async function init(){
 icon();
 await Promise.all(['sim','real'].map(async k=>state[k]=await(await fetch(k+'.json')).json()));
 const [view,id]=location.hash.slice(1).split('-'),k=view==='real'?'real':'sim';
 change(k,Math.max(0,state[k].findIndex(x=>x.id===id)));
 $('play').disabled=false;
 $('prev').onclick=()=>select(index-1);$('next').onclick=()=>select(index+1);
 $('pick').onchange=e=>select(+e.target.value);
 $('sim').onclick=()=>change('sim');$('real').onclick=()=>change('real');
}
init().catch(e=>{$('error').textContent='Could not load the comparison. Please refresh.';console.error(e)});
