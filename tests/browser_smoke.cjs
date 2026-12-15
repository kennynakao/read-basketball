const fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm');
const zlib=require('node:zlib');
const html=fs.readFileSync(process.argv[2]||require('node:path').join(__dirname,'../index.html'), 'utf8');
const encoded=html.match(/id="payload"[^>]*>([^<]+)</)[1];
const data=JSON.parse(zlib.gunzipSync(Buffer.from(encoded,'base64')));
const code=[...html.matchAll(/<script>([\s\S]+?)<\/script>/g)].map(z=>z[1]);
class Element {
  constructor(){this.dataset={};this.value='';this.children=[];this.style={};this.innerHTML='';this.textContent='';this.map=new Map();}
  replaceChildren(...children){this.children=children;this.textContent='';}
  append(...items){this.children.push(...items);}
  add(item){this.children.push(item);if(this.children.length===1)this.value=item.value;}
  querySelector(selector){if(!this.map.has(selector))this.map.set(selector,new Element());return this.map.get(selector);}
  setAttribute(){}
  showModal(){this.open=true;}
  close(){this.open=false;}
}
const ids=new Map([...html.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],new Element()]));
ids.get('payload').textContent=encoded;
ids.get('evaluation').value='final';
const document={getElementById:(id)=>ids.get(id),createElement:()=>new Element(),querySelectorAll:()=>[],addEventListener(){}};
const sandbox=vm.createContext({document,window:{},Option:class {constructor(text,value){this.text=text;this.value=value;}},performance,
  Blob,Response,DecompressionStream,URL,atob,cancelAnimationFrame(){}});
vm.runInContext(code[0],sandbox);
sandbox.READpredict=sandbox.window.READpredict;
sandbox.drawCourt=()=>{};
vm.runInContext(code[1].split('boot().catch(')[0],sandbox);
const run=expr=>vm.runInContext(expr,sandbox);
(async()=>{
  await run('boot()');
  const get=id=>ids.get(id);
  const v2=Boolean(data.v2);
  assert.equal(get('mode').value,v2?'early':'cloud');
  for(const item of get('mode').children){run('selectMode('+JSON.stringify(item.value)+')');assert.match(get('scope').textContent,/cutoffs/);}
  get('bench').value='video';run('benchmark()');assert.match(get('scope').textContent,/separate video experiment/);
  if(!v2)return console.log('Legacy app boots and model navigation still works.');
  run("selectMode('v2-motion')");
  const firstId=run('clip.id');
  assert.equal(get('compare-play').children.length,3);
  get('compare-play').children[1].onclick();
  assert.equal(run('clip.id'),firstId);
  assert.equal(get('mode').value,'v2-motion');
  get('compare-play').children[2].onclick();
  assert.equal(get('mode').value,'early');
  assert.equal(run('clip.id'),firstId);
  assert.match(get('scope').textContent,/7 games.*January 14–15/);
  assert.match(get('metrics').innerHTML,/Early calls/);
  assert.match(get('metrics').innerHTML,/35.0%/);
  get('evaluation').value='blind';run('benchmark()');
  run("selectMode('v2-motion')");
  assert.equal(run('clip.read.prediction!==clip.prediction || series["v2-motion"].clips.some(c=>c.read.prediction!==c.prediction)'),true);
  assert.equal(get('split-field').hidden,false);
  assert.match(get('metrics').innerHTML,/Always Other baseline/);
  assert.match(get('scope').textContent,/44 games.*8 separate validation/);
  assert.match(get('scope').textContent,/January 13/);
  get('evaluation').value='fresh';run('benchmark()');assert.match(get('scope').textContent,/January 12/);
  get('evaluation').value='historical';run('benchmark()');assert.match(get('scope').textContent,/12 games.*historical/);
  get('openmiss').onclick();
  assert.equal(get('correct').value,'no');
  assert(get('logrows').children.length>0);
  assert(get('logrows').children.every(e=>e.innerHTML.includes('×')));
  run("selectMode('v2-position')");
  assert.equal(run('clip.id'),firstId);
  assert.equal(get('film-review').hidden,false);
  assert.equal((get('film-reads').innerHTML.match(/<tr>/g)||[]).length,8);
  const file={size:42,text:async()=>JSON.stringify(data.film[0])};
  await get('file').onchange({target:{files:[file]}});
  assert.match(get('answer').children[0].textContent,/READ v2.*score/);
  const motionInput=await fetch(get('motion-example').href).then(response=>response.json());
  assert.equal(motionInput.schema,'read-motion-v2');
  assert.equal(motionInput.features.length,150);
  assert.equal(motionInput.inputEndTime,motionInput.cutoffSeconds);
  assert.deepEqual(await fetch(get('example').href).then(response=>response.json()),data.film[0]);
  let submitted=0;
  const infer=sandbox.READpredict.fromMotionPrefix;
  sandbox.READpredict.fromMotionPrefix=(features,fit)=>{submitted++;return infer(features,fit)};
  async function upload(input) {
    await get('file').onchange({target:{files:[{size:50,text:async()=>JSON.stringify(input)}]}});
    return get('answer');
  }
  const name='<img src=x onerror=alert(1)>';
  let answer=await upload({...motionInput,handlerName:name});
  assert.equal(submitted,1);
  assert.match(answer.children[0].textContent,/Early calls · motion · .*score/);
  assert(answer.children[0].textContent.endsWith(name));
  assert.equal(answer.children[0].innerHTML,'');
  answer=await upload({...motionInput,inputEndTime:motionInput.cutoffSeconds+.01});
  assert.match(answer.textContent,/after the forecast cutoff/);
  assert.equal(submitted,1);
  answer=await upload({...motionInput,inputEndTime:'0'});
  assert.match(answer.textContent,/needs numeric/);
  answer=await upload({...motionInput,features:motionInput.features.slice(0,149)});
  assert.match(answer.textContent,/exactly 150 finite/);
  answer=await upload({...motionInput,features:[...motionInput.features.slice(0,149),'4']});
  assert.match(answer.textContent,/exactly 150 finite/);
  assert.equal(submitted,1);
  answer=await upload(data.film[0]);
  assert.match(answer.children[0].textContent,/READ v2.1 · two snapshots · .*score/);
  assert.equal(submitted,1);
  run("selectMode('always-other')");
  assert.equal(run('clip.read.prediction'),'other');
  assert.match(get('bars').innerHTML,/always calls Other/);
  get('bench').value='cloud';run('benchmark()');
  assert.match(get('metrics').innerHTML,/Original action model/);
  assert.throws(()=>run('READpredict.fromMotionPrefix([],D.v2.motion)'),/Invalid action model weights/);
  assert.equal(run('series["v2-motion"].clips.length'),30);
  console.log('Offline v2 mock verified: model defaults, all model options, benchmarks, misses, film, and file import.');
})().catch(e=>{console.error(e);process.exitCode=1;});
