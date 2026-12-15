const assert = require('node:assert/strict'), fs=require('node:fs'), vm=require('node:vm'), zlib=require('node:zlib');
const base=require('node:path').join(__dirname,'..');
const html=fs.readFileSync(base+'/index.html','utf8');
const data=JSON.parse(zlib.gunzipSync(Buffer.from(html.match(/id="payload"[^>]*>([^<]+)</)[1],'base64')));
const scripts=Array.from(html.matchAll(/<script>([\s\S]+?)<\/script>/g)).map(x=>x[1]);
const box={window:{}};vm.runInNewContext(scripts[0],box);
const predict=box.window.READpredict;
const points = JSON.parse(fs.readFileSync(base+'/reports/hybrid-checks.json','utf8'));
const {motion,position,features}=data.v2;
let worst=0;
for(const p of points){
  const result=predict.fromMotionPrefix(p.x,motion);
  const checks=Object.values(result.probabilities);
  for (let j=0;j<checks.length;j++) worst=Math.max(worst,Math.abs(checks[j]-p.probabilities.motion[j]));
}
assert.ok(worst<1e-10,'Motion parity');
assert.throws(()=>predict.fromMotionPrefix(points[0].x.slice(0,93),motion));
assert.throws(()=>predict.fromMotionPrefix(points[0].x,position));
for(const c of data.model.clips){
  const row=features[c.id];
  const read=predict.fromMotionPrefix(row,motion);
  assert.ok(motion.labels.includes(read.prediction));
  const result=predict.fromExactReplayFrames(c,position,c.pair.priorFrame,c.pair.cutoffFrame);
  assert.ok(position.labels.includes(result.prediction));
}
for(const film of data.film){
  const r=predict(film,position);
  assert.deepEqual(r,predict({...film,frames:[...film.frames,{t:5,players:[]}]},position));
}
const reviewed=JSON.parse(fs.readFileSync(base+'/reports/v2-film.json','utf8'));
assert.equal(Object.keys(reviewed).length,data.film.length);
data.film.forEach((film,i)=>{
  const actual=predict(film,position);
  const expected=Object.values(reviewed)[i].position;
  assert.equal(actual.prediction,expected.prediction);
  for (const [k,v] of Object.entries(actual.probabilities))
    assert.ok(Math.abs(v-expected.probabilities[k])<1e-7,k+' '+i);
});
console.log('Verified',points.length,'frozen scores and',data.model.clips.length,'motion replays. Maximum absolute difference',worst);

const holdout=JSON.parse(fs.readFileSync(base+'/reports/early-checks.json','utf8'));
const earlyChoice={...motion, mix:{...motion.mix,alpha:data.v2.early.alpha,offset:data.v2.early.offset}};
for(const row of holdout){
  const scores=Object.values(predict.fromMotionPrefix(row.x,earlyChoice).probabilities);
  scores.forEach((v,i)=>assert.ok(Math.abs(row.scores[i]-v)<1e-10,'Early score parity'));
}
console.log('Verified',holdout.length,'early model predictions');
