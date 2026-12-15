/* READ • browser replay, offline inference, and complete benchmark summaries. */
'use strict';
const $ = id => document.getElementById(id);
const put = (id,s) => $(id).textContent=s;
const icon = id => '<svg aria-hidden="true"><use href="#'+id+'"/></svg>';
const label = {handoff:'Handoff',kick_out:'Kick-out',give_and_go:'Give-and-go',screen:'Screen',drive:'Drive',pass:'Pass',shot:'Shot',other:'Other',reversal:'Reversal','2PT':'Two-point','3PT':'Three-point'};
const descriptions = {
  reversal:'Look for the ball to travel from one wing to the other in one or two passes.',
  kick_out:'Look for a pass from near the rim to a teammate on the perimeter.',
  handoff:'Watch for a close exchange between two teammates on the move.',
  give_and_go:'Watch the passer cut toward the rim and get the ball back.',
  pass:'Watch for a pass that reaches a teammate.',
  shot:'Watch for the ball to leave the handler’s hands on a rising path toward the rim.',
  screen:'Watch for the handler to move past a teammate and gain separation from a defender.',
  drive:'Watch for the handler to accelerate toward the rim.',
  other:'The model expects no qualifying action to start inside the next 1.5 seconds.'
};
const pct = x => Number.isFinite(x) ? (100*x).toFixed(1)+'%' : '—';
const count = x => x.toLocaleString('en-US');
const clock = s => Math.floor(Math.max(0,s)/60)+':'+String(Math.floor(Math.max(0,s)%60)).padStart(2,'0');
const who = (c,id) => c.players.find(p=>String(p.id)===String(id))?.name || 'Handler';
const opt = (key,name) => new Option(name,key);
const ranked = scores => Object.entries(scores).sort((a,b)=>b[1]-a[1]);
const state={names:true,trails:true,speed:1,active:false,frame:0};
let D, series={}, selected, idx, clip, t=0, start, end, phase, raf, prev;
function forecast(c,fit){
  // Strip labels, events and future samples before the inference boundary.
  const input={players:c.players.map(({id,team})=>({id,team})),handler:c.handler,
    cutoffTime:0,historyTime:c.historyTime,frames:c.frames.filter(f=>f.t<=0)};
  if(c.pair) return READpredict.fromExactReplayFrames(input,fit,c.pair.priorFrame,c.pair.cutoffFrame);
  return READpredict(input,fit);
}
function selectMode(key){
  const samePlay=clip?.id;
  pause();
  $('mode').value=key;
  selected=series[key];
  put('lognote',selected.note || 'These are selected examples. Benchmark figures cover the full eligible test set.');
  put('scopeInput',selected.note || '');
  $('filter').replaceChildren(opt('all','All forecasts'),...selected.fit.labels.map(x=>opt(x,label[x])));
  $('correct').value='all';
  $('bench').value=key;
  benchmark();
  openClip(Math.max(0,selected.clips.findIndex(c=>c.id===samePlay)));
}
function openClip(i){
  pause();
  idx=(i+selected.clips.length)%selected.clips.length;
  clip=selected.clips[idx];
  t=0;start=clip.frames[0].t;end=clip.frames.at(-1).t;phase=null;
  put('counter',String(idx+1).padStart(2,'0')+' / '+selected.clips.length);
  $('teams').innerHTML=clip.offense+' <i>vs</i> '+clip.defense;
  $('key').innerHTML='<i></i>'+clip.offense+'<i></i>'+clip.defense+'<i></i>Ball handler';
  put('kind',selected.source+' · 1.5 s');
  $('timeline').querySelector('.tick').style.left=pct(-start/(end-start));
  render();
}
function sidebar(next){
  const call=clip.read.prediction, event=clip.event;
  const hasCall=next!=='setup', revealed=next==='result';
  $('forecast').innerHTML='<h3>'+(hasCall?label[call]:'Tracking…')+'</h3><p></p>';
  $('forecast').querySelector('p').textContent=hasCall?who(clip,clip.handler)+' · '+clip.offense:'Approaching the forecast frame';
  $('bars').innerHTML=hasCall?(clip.read.probabilities?ranked(clip.read.probabilities).slice(0,3).map(([k,v])=>
    '<div class="bar"><div>'+label[k]+'<strong>'+pct(v)+'</strong></div><span><i style="width:'+pct(v)+'"></i></span></div>').join(''):
    '<p>This baseline always calls Other.</p>'):
    '<p>Playback will pause at the forecast frame.</p>';
  const msg=$('explain'), heading=document.createElement('b');msg.replaceChildren(heading);
  if(revealed){
    const same=call===clip.truth;
    heading.textContent=(same?'Matched':'Missed')+' · '+label[clip.truth]+(event?' at +'+event.time.toFixed(2)+' s':'');
    heading.className=same?'hit':'';
    const chain=(event?.actors||[]).map(id=>who(clip,id).split(' ').at(-1)).join(' → ');
    msg.append((chain?chain+'. ':'')+(event?.evidence||'No qualifying labeled action started within 1.5 seconds.'));
  } else {
    heading.textContent=hasCall?'What to watch':'Tracking replay';
    msg.append(hasCall?(selected.evaluate==='baseline'?'The comparison ignores tracking and predicts Other on every cutoff.':descriptions[call]):'The replay shows the lead-in to the forecast.');
  }
  put('phase',({setup:'Setup',locked:'Forecast locked',playing:'After forecast',result:'Outcome'})[next]);
  const b=$('reveal');
  if(revealed) b.innerHTML='Next play '+icon('next');
  else if(next==='setup') b.innerHTML='Jump to forecast '+icon('next');
  else if(next==='playing') b.innerHTML='Skip to result '+icon('next');
  else b.innerHTML=icon('play')+'Show outcome';
}
function render(){
  const p=(t-start)/(end-start);
  $('slider').value=Math.round(1000*p);
  $('progress').style.width=pct(p);
  const time=(t<-.005?'−':t>.005?'+':'')+Math.abs(t).toFixed(2)+' s';
  $('slider').setAttribute('aria-valuetext',time);put('time',time);
  put('clock','Q'+clip.quarter+'  ·  '+clock(clip.clock-t));
  const next=t<0?'setup':t===0?'locked':t>=1.5||t===end?'result':'playing';
  if(phase!==next) {phase=next;sidebar(next)}
  drawCourt($('court'),clip,t,state);
  if (D.v2) compareOnPlay(next);
}
function compareOnPlay(next){
  const el=$('compare-play');
  const models=[['cloud','Original'],['v2-motion','Overall accuracy'],['early','Early calls']];
  if (!['cloud','v2-position','v2-motion','always-other','early','neuralMotion','neuralPosition'].includes($('mode').value)){
    el.hidden=true;return;
  }
  const locked=next!=='setup';
  const items=models.map(([key,name])=>[key,name,series[key]?.clips.find(c=>c.id===clip.id)]);
  el.hidden=items.some(([, ,c])=>!c);
  if(el.hidden)return;
  const token=clip.id+'/'+$('mode').value+'/'+next;
  if(el.dataset.play===token)return;
  el.dataset.play=token;
  el.replaceChildren(...items.map(([key,name,c])=>{
    const button=document.createElement('button');
    const data=c.read;
    button.setAttribute('aria-pressed',String(key===$('mode').value));
    button.title='View this possession with '+name;
    const head=document.createElement('span'), result=document.createElement('b');
    head.textContent=name;
    result.textContent=locked ? label[data.prediction] : 'Waiting';
    if(next==='result')result.textContent+=c.truth===data.prediction?' ✓':' ×';
    button.append(head,result);
    button.onclick=()=>{const before=t;selectMode(key);seek(before)};
    return button;
  }));
}
function playerIcon(){
  const label=state.active?'Pause':t>=end?'Replay':'Play';
  $('toggle').setAttribute('aria-label',label);
  $('toggle').innerHTML=icon(label==='Pause'?'pause':label==='Replay'?'again':'play');
}
function pause(){cancelAnimationFrame(raf);state.active=false;playerIcon()}
function play(){
  pause();
  if(t>=end)t=start;
  state.active=true;prev=performance.now();playerIcon();
  function frame(now){
    const old=t;
    t=Math.min(end,t+Math.max(0,Math.min(0.1,(now-prev)/1000))*state.speed);prev=now;
    if(old<0&&t>=0){t=0;pause()}
    else if(t===end)pause();
    render();if(state.active)raf=requestAnimationFrame(frame);
  }
  raf=requestAnimationFrame(frame);
}
function seek(x){pause();t=x;render();playerIcon()}
function shown(){
  const yes=$('correct').value, filter=$('filter').value;
  return selected.clips.map((c,i)=>({c,i})).filter(({c})=>
    (filter==='all'||filter===c.read.prediction)&&(yes==='all'||(yes==='yes')===(c.truth===c.read.prediction)));
}
function log(){
  const rows=shown();
  $('logrows').replaceChildren(...rows.map(({c,i})=>{
    const e=document.createElement('button');e.className='logrow';
    const hit=c.truth===c.read.prediction;
    e.innerHTML='<span>'+c.offense+' vs '+c.defense+'<small>Q'+c.quarter+' · '+clock(c.clock)+'</small></span>'+
      '<span>'+label[c.read.prediction]+'<small>Forecast</small></span><span>'+label[c.truth]+'<small>Observed</small></span>'+
      '<i class="'+(hit?'hit':'')+'">'+(hit?'✓':'×')+'</i>';
    e.onclick=()=>{$('log').close();openClip(i)};
    return e;
  }));
  if(!rows.length)put('logrows','No replays match these filters.');
  $('csv').disabled=!rows.length;
}
function csv(){
  const body=['game,quarter,clock_seconds,offense,forecast,score,observed,match,onset_seconds',
    ...shown().map(({c})=>[c.gameId,c.quarter,c.clock,c.offense,c.read.prediction,
       c.read.probabilities?.[c.read.prediction]?.toFixed(6)??'',c.truth,c.read.prediction===c.truth,c.event?.time??''].join(','))].join('\r\n');
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([body],{type:'text/csv'}));a.download='READ-'+$('mode').value+'.csv';a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
const v2Rows = {
  early:'Early calls',
  motion:'Overall accuracy',
  position:'READ v2.1 · two snapshots',
  neuralMotion:'First retrain · motion',
  neuralPosition:'First retrain · snapshots',
  old:'Original action model',
  baseline:'Always Other baseline'
};
function v2Benchmark(model){
  const r=D.v2.report;
  const split=$('evaluation').value;
  const all=r[split];
  const selectedReport=all[model];
  const used=Array.isArray(r.trainingGames)?r.trainingGames.length:0;
  const validity=Array.isArray(r.validationGames)?r.validationGames.length:0;
  const games=all.games;
  const gameCount=games?Object.keys(games).length:0;
  put('scope',count(selectedReport.samples)+' eligible cutoffs'+(gameCount?' across '+gameCount+' games':'')+
    ' in the '+(split==='final'?'January 14–15 test':split==='blind'?'January 13 test':split==='fresh'?'January 12 test':'historical holdout')+'. '+
    (used&&validity?'READ v2.1 fitted on '+used+' games and selected on '+validity+' separate validation games. ':'')+
    'Each row uses the same cutoffs. The December replays are selected examples.'+(split==='final'?' An eighth game had no eligible windows.':''));
  const metrics=$('metrics');
  const stats=Object.entries(v2Rows).map(([key,title])=>{
    const summary=all[key];
    return '<tr'+(key===model?' class="active-row"':'')+'><th scope="row">'+title+'</th><td>'+
      pct(summary.accuracy)+'</td><td>'+pct(all.subsets.earlyNamed[key].accuracy)+'</td><td>'+summary.macroF1.toFixed(3)+'</td></tr>';
  }).join('');
  const classes=selectedReport.byClass;
  const details=Object.entries(classes).map(([key,c])=>'<tr><th scope="row">'+label[key]+'</th><td>'+
    count(c.support)+'</td><td>'+(c.predicted?pct(c.precision):'—')+'</td><td>'+pct(c.recall)+'</td></tr>').join('');
  const named=Object.entries(classes).filter(([key])=>key!=='other').map(([,c])=>c);
  const called=named.reduce((n,c)=>n+c.predicted,0);
  const matched=named.reduce((n,c)=>n+c.truePositive,0);
  metrics.innerHTML='<table class="comparison"><caption>Same plays, different forecasts</caption><thead><tr><th scope="col">Model</th>'+
    '<th scope="col">Accuracy</th><th scope="col">Early</th><th scope="col">Macro F1</th></tr></thead><tbody>'+stats+'</tbody></table>'+
    '<table><caption>'+v2Rows[model]+'</caption><thead><tr><th scope="col">Label</th><th scope="col">Actual</th>'+
    '<th scope="col">Precision</th><th scope="col">Recall</th></tr></thead><tbody>'+details+'</tbody></table>'+
    '<p>'+(called?count(matched)+' of '+count(called)+' named calls matched the tracking label ('+pct(matched/called)+').':
      'This row made no named calls.')+'</p>';
  const early=all.subsets?.earlyNamed?.[model];
  if (early && model!=='baseline')metrics.innerHTML+='<p>When a labeled action began at least 0.45 seconds after the freeze, the model identified the right action on '+pct(early.accuracy)+' of '+count(early.samples)+' such windows.</p>';
  const a=D.v2.alerts?.[model]?.[split];
  if(a)metrics.innerHTML+='<details><summary>Most confident action calls</summary><p>Keeping only named calls above the validation set’s 90th percentile leaves '+count(a.calls)+' windows ('+pct(a.fractionOfWindows)+' of all windows). '+count(a.correct)+' were correct, giving '+pct(a.precision)+' precision. This catches '+pct(a.namedRecall)+' of all windows with a labeled action. The main results include every eligible cutoff.</p></details>';
}
function benchmark(){
  const k=$('bench').value, video=k==='video';
  const variant=series[k]?.evaluate;
  $('split-field').hidden=!variant;
  if(variant){v2Benchmark(variant);return;}

  const r=series[k]?.report || D[k];
  const scope=r.holdout || r.splits?.test || r;
  const m=scope.aggregate || scope.pooled || scope.model;
  const b=scope.majorityBaseline||scope.baseline||r.baselines?.trainMajority;
  const classes=m.classes||m.byClass||m.perLabel;
  const total=scope.clips||m.samples;
  const n=Object.keys(scope.games||r.holdoutGames).length;
  const g=r.trainingGames?.length||Object.keys(r.training||{}).length;
  put('scope',video?'A separate video experiment classified the first captioned shot type or “other” from the first 0.8 seconds. '+total+' clips from '+n+' held-out games. The action may already be visible.':
     count(total)+' overlapping cutoffs from '+n+' held-out games. Fitted on '+g+' earlier game'+(g>1?'s':'')+'. '+(k==='cloud'?'For comparison, the gallery re-scores 30 earlier December examples outside the January test.':'The replay gallery is a selection of hits and misses.'));
  const named=Object.entries(classes).filter(([k])=>k!=='other').map(([,v])=>v);
  const right=named.reduce((s,v)=>s+(v.correct??v.truePositive??0),0);
  const calls=named.reduce((s,v)=>s+(v.predicted||0),0);
  const stats=[['Accuracy',pct(m.accuracy)],['Baseline',pct(b.accuracy)],['Macro F1',m.macroF1.toFixed(3)]];
  $('metrics').innerHTML='<div class="stats">'+stats.map(([k,v])=>'<div class="stat"><small>'+k+'</small><b>'+v+'</b></div>').join('')+'</div>'+
    '<p>Always predicting the most frequent training class scores '+b.macroF1.toFixed(3)+' macro F1.</p>'+
    '<table><thead><tr><th>Label</th><th>Actual</th><th>Precision</th><th>Recall</th></tr></thead><tbody>'+
    Object.entries(classes).map(([k,v])=>'<tr><td>'+label[k]+'</td><td>'+count(v.support)+'</td><td>'+(v.predicted===0?'—':pct(v.precision))+'</td><td>'+pct(v.recall)+'</td></tr>').join('')+
    '</tbody></table><p>'+(video?'This measures clip classification. It cannot establish anticipation.':count(right)+' of '+count(calls)+' named calls matched the tracking label ('+pct(right/calls)+').')+'</p>';
}
function readMotionSnapshot(input, fit){
  if(!fit)throw new Error('This offline edition does not include the READ v2 motion model.');
  const {features,cutoffSeconds,inputEndTime,handlerName}=input;
  if(!Number.isFinite(cutoffSeconds)||!Number.isFinite(inputEndTime))
    throw new Error('A motion snapshot needs numeric cutoffSeconds and inputEndTime values.');
  if(inputEndTime>cutoffSeconds)
    throw new Error('The snapshot includes tracking after the forecast cutoff.');
  if(!Array.isArray(features)||features.length!==150||features.some(v=>!Number.isFinite(v)))
    throw new Error('A motion snapshot needs exactly 150 finite features.');
  if(typeof handlerName!=='string')throw new Error('A motion snapshot needs a handlerName string.');
  return READpredict.fromMotionPrefix(features,fit);
}
function jsonLink(element, value){
  element.href=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
}
function wire(){
  $('prior').onclick=()=>openClip(idx-1);
  $('nextclip').onclick=()=>openClip(idx+1);
  $('mode').onchange=e=>selectMode(e.target.value);
  $('bench').onchange=$('evaluation').onchange=benchmark;
  $('toggle').onclick=()=>state.active?pause():play();
  $('rewind').onclick=()=>{seek(start);play()};
  $('slider').oninput=e=>{const v=start+(end-start)*e.target.value/1000;seek(Math.abs(v)<.035?0:v)};
  $('speed').onclick=()=>{state.speed=({1:.5,.5:.25,.25:1.5,1.5:1})[state.speed];put('speed',state.speed+'×')};
  for(const k of ['names','trails']) $(k).onclick=()=>{state[k]=!state[k];$(k).setAttribute('aria-pressed',state[k]);render()};
  $('reveal').onclick=()=>{if(phase==='setup')seek(0);else if(phase==='result')openClip(idx+1);else if(phase==='playing')seek(Math.min(1.55,end));else play()};
  document.querySelectorAll('.close').forEach(b=>b.onclick=()=>b.closest('dialog').close());
  const movie=$('demo').querySelector('video');
  $('watch').onclick=()=>{pause();$('demo').showModal();movie.play().catch(()=>{})};
  $('demo').onclose=()=>movie.pause();
  $('openlog').onclick=()=>{pause();$('correct').value='all';log();$('log').showModal()};
  $('openmiss').onclick=()=>{pause();$('filter').value='all';$('correct').value='no';log();$('log').showModal()};
  $('filter').onchange=$('correct').onchange=log;
  $('csv').onclick=csv;
  $('openimport').onclick=()=>{pause();$('import').showModal()};
  jsonLink($('example'),D.film[0]);
  const importedAction=D.v2?.position || D.cloudfit || D.model.fit;
  const importName=D.v2?'READ v2.1 · two snapshots':'Next action';
  if(D.v2){
    filmForecasts(importedAction);
    const c=D.model.clips[0];
    const cutoff=Number.isFinite(c.archiveTime)?c.archiveTime:0;
    jsonLink($('motion-example'),{
      schema:'read-motion-v2',features:D.v2.features[c.id],cutoffSeconds:cutoff,inputEndTime:cutoff,
      handlerName:who(c,c.handler)
    });
    $('motion-import').hidden=false;
  }
  let importRequest=0;
  $('file').onchange=async e=>{
    const file=e.target.files[0];if(!file)return;
    const request=++importRequest;
    e.target.value='';
    const answer=$('answer');answer.replaceChildren();
    try{
      if(file.size>8000000)throw new Error('Please supply a short tracking file under 8 MB.');
      const input=JSON.parse(await file.text());
      if(request!==importRequest)return;
      if(input?.schema==='read-motion-v2'){
        const isEarly=$('mode').value!=='v2-motion';
        const out=readMotionSnapshot(input,isEarly?series.early.fit:D.v2?.motion);
        const p=document.createElement('p');
        const handler=input.handlerName.trim();
        p.textContent=(isEarly?'Early calls · motion · ':'Overall accuracy · motion · ')+label[out.prediction]+' · '+pct(out.probabilities[out.prediction])+
          ' score'+(handler?' · '+handler:'');
        answer.append(p);
        return;
      }
      if(!Array.isArray(input?.frames))throw new Error('Choose a two-frame tracking file or an exported READ v2 motion snapshot.');
      for(const [name,fit] of [[importName,importedAction],['Team pattern',D.tacticfit||D.patterns.fit]]){
        const p=document.createElement('p');
        try{const out=READpredict(input,fit);p.textContent=name+' · '+label[out.prediction]+' · '+pct(out.probabilities[out.prediction])+' score'}
        catch(err){p.textContent=name+' · '+err.message}
        answer.append(p);
      }
    }catch(err){
      if(request===importRequest)answer.textContent=err.message;
    }
  };
  document.addEventListener('keydown',e=>{
    if(document.querySelector('dialog[open]') || e.target.closest('input,select,button,a,summary')||e.ctrlKey||e.metaKey||e.altKey)return;
    if(e.code==='Space'){e.preventDefault();$('toggle').click()}
    if(e.code==='ArrowRight'||e.code==='ArrowLeft'){e.preventDefault();seek(Math.max(start,Math.min(end,t+(e.code==='ArrowRight'?.1:-.1))))}
  });
  document.querySelectorAll('nav a').forEach(a=>a.onclick=()=>document.querySelectorAll('nav a').forEach(b=>b.classList.toggle('current',b===a)));
}
function filmForecasts(fit){
  const examples=[
    ['Cleveland vs Brooklyn · before the pass','pass'],
    ['Cleveland vs Brooklyn · before the shot','shot'],
    ['Indiana vs Cleveland · before the inbound','pass'],
    ['Indiana vs Cleveland · before the shot','shot'],
    ['Prince · post entry','pass'],
    ['Lillard · return pass','pass'],
    ['Williams · perimeter exchange','pass']
  ];
  const rows=D.film.map((input,i)=>{
    const out=READpredict(input,fit);
    const [title,observed]=examples[i];
    const old=READpredict(input,D.cloudfit).prediction;
    return '<tr><th scope="row">'+title+'</th><td>'+label[old]+'</td><td class=strong>'+label[out.prediction]+'</td><td>'+label[observed]+'</td></tr>';
  }).join('');
  $('film-reads').innerHTML='<table><caption>Two-frame film forecasts</caption><thead><tr><th scope="col">Reviewed cutoff</th>'+
    '<th scope="col">Original</th><th scope="col">v2.1</th><th scope="col">Film</th></tr></thead><tbody>'+rows+'</tbody></table>';
  $('film-review').hidden=false;
}
async function boot(){
  const raw=Uint8Array.from(atob($('payload').textContent.trim()),c=>c.charCodeAt(0));
  D=JSON.parse(await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).text());
  const add=(key,title,source,clips,fit,report,first=0,evaluate=null, note='', predict=forecast)=>{
    const list=clips.map(c=>({...c,read:predict(c,fit)}));
    if(key==='tactic'){
      const order=[first,33,36,73,51,19];
      const front=[...new Set(order.map(i=>list[i]).filter(Boolean))];
      list.splice(0,list.length,...front,...list.filter(c=>!front.includes(c)));
    }else{
      const initial=first==='action'?list.findIndex(c=>c.truth!=='other'&&c.truth===c.read.prediction&&c.event?.time>.35):first;
      if(initial>0)list.unshift(...list.splice(initial,1));
    }
    series[key]={clips:list,fit,report,source,evaluate,note};
    $('mode').add(opt(key,title));$('bench').add(opt(key,title));
  };
  $('mode').replaceChildren();$('bench').replaceChildren();
  if(D.v2){
    const {model:{clips},v2}=D;
    const earlyFit={...v2.motion,mix:{...v2.motion.mix,alpha:v2.early.alpha,offset:v2.early.offset}};
    add('early','Early calls · motion','Early calls',clips,earlyFit,v2.report,'action','early',
      'This mode looks for developing actions. It makes more early calls and more false alarms. These December replays are selected examples.',
      (c,fit)=>READpredict.fromMotionPrefix(v2.features[c.id],fit));
    add('v2-motion','Overall accuracy · motion','Overall',clips,v2.motion,v2.report,'action','motion',
      'These selected December plays use 150 measurements from tracking through the freeze. Switch models to compare the same possession.',
      (c,fit)=>READpredict.fromMotionPrefix(v2.features[c.id],fit));
    add('v2-position','READ v2.1 · two snapshots','v2.1 position',clips,v2.position,v2.report,'action','position',
      'This model sees two player snapshots. It also scores the reviewed film and two-frame uploads.');
    add('always-other','Always Other baseline','Baseline',clips,v2.position,v2.report,0,'baseline',
      'Always calls Other without looking at the play. Compare its results with either new model.',
      ()=>({prediction:'other',probabilities:null}));
    add('neuralMotion','First retrain · motion','Neural',clips,{...v2.motion,mix:null},v2.report,0,'neuralMotion',
      'The first retrain uses the same tracking history without the decision trees.',
      (c,fit)=>READpredict.fromMotionPrefix(v2.features[c.id],fit));
    add('neuralPosition','First retrain · snapshots','Neural',clips,{...v2.position,mix:null},v2.report,0,'neuralPosition',
      'The first retrain uses only two manually supplied positions per player.');
  }
  if(D.tacticfit && D.tacticClips){
    const first=D.tacticClips.findIndex(c=>c.prediction==='kick_out'&&c.correct&&c.offense==='GSW'&&c.event?.time>.5);
    add('tactic','Team patterns · Azure','Azure',D.tacticClips,D.tacticfit,D.tactic,first);
  }
  if(D.cloudfit)add('cloud','Original actions · Azure','Original',D.model.clips,D.cloudfit,D.cloud,0,D.v2?'old':null,
    'December examples re-scored with the earlier action model. Its original January test used separate games.');
  add('patterns','Team patterns · pilot','Pilot',D.patterns.clips,D.patterns.fit,D.patterns.report,19);
  add('model','On-ball actions · pilot','Pilot',D.model.clips,D.model.fit,D.model.report,0);
  if(D.video)$('bench').add(opt('video','Clip classifier · Azure'));
  wire();selectMode(D.v2?'early':series.cloud?'cloud':'model');
}
boot().catch(err=>{$('error').hidden=false;put('error','The replay could not load. Please use a current browser. '+err.message);console.error(err)});
