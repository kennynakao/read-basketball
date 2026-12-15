// Check all browser forecasts against the archived scores, including bundled data.
const assert = require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),zlib=require('node:zlib');
const html=fs.readFileSync(require('node:path').join(__dirname,'../index.html'),'utf8');
const D=JSON.parse(zlib.gunzipSync(Buffer.from(html.match(/id="payload"[^>]*>([^<]+)</)[1],'base64')));
const scripts=Array.from(html.matchAll(/<script>([\s\S]+?)<\/script>/g)).map(x=>x[1]);
const box={window:{}};vm.runInNewContext(scripts[0],box);
box.READpredict=box.window.READpredict;
vm.runInNewContext(scripts[1].split('boot().catch(')[0],box);
let peak=0,n=0;
for(const [list,weights] of [[D.patterns.clips,D.patterns.fit],[D.model.clips,D.model.fit],[D.tacticClips,D.tacticfit]]){
  for(const c of list) {
    const model=box.forecast(c,weights);
    assert.equal(model.prediction,c.prediction,c.id);
    const trimmed={...c,truth:null,prediction:'bad',event:null,frames:c.frames.filter(f=>f.t<=0)};
    assert.deepEqual(model,box.forecast(trimmed,weights));
    for(const [k,v] of Object.entries(model.probabilities)) peak=Math.max(peak,Math.abs(v-c.probabilities[k]));
    assert(peak<1e-5,c.id);n++;
    if(weights===D.model.fit&&D.cloudfit)assert.equal(box.forecast(c,D.cloudfit).inputEndTime,0);
  }
}
console.log('Verified '+n+' replays. Largest score difference',peak);
for(const film of D.film){
  for(const w of [D.patterns.fit,D.model.fit,D.cloudfit,D.tacticfit].filter(Boolean)) {
    const r=box.READpredict(film,w);
    assert.deepEqual(r,box.READpredict({...film,frames:[...film.frames,{t:5,players:[]}]},w));
  }
}
