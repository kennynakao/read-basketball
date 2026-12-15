/* Node-only parity checks using the release's bundled examples. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repo = path.resolve(__dirname, '..');
const examples = path.join(repo, 'examples');
const read = filename => JSON.parse(fs.readFileSync(path.join(examples, filename), 'utf8'));
const script = fs.readFileSync(path.join(repo, 'web', 'predict.js'), 'utf8');
const sandbox = {window: {}};
vm.runInNewContext(script, sandbox);
assert.deepEqual(Object.keys(sandbox.window), ['READpredict']);
const predict = sandbox.window.READpredict;

const action = read('model/fitted.json');
const patterns = read('patterns/fitted.json');
const actionReplays = read('model/replays.json').clips;
const patternReplays = read('patterns/replays.json').clips;
const exactFrames = read('model/replay-exact-frames.json');

// Frozen Python forecast outputs for the four checked broadcast inputs.
const filmExpectations = {
  'ha-pass': ['pass', 'H', [.3232295950792164, .4945541683225096, .12652498913797344, .024022890176376228, .03166835728392438]],
  'ha-shot': ['shot', 'A', [.20355886246614974, .14129304453937494, .05080039833796215, .001207890141405442, .6031398045151077]],
  'second-pass': ['drive', 'H', [.2993744352442461, .10852769626570684, .3710094073939329, .15616170701369708, .06492675408241708]],
  'second-shot': ['other', 'A', [.35231311344306193, .2670958417422698, .2331148466826644, .12691882780278482, .02055737032921901]]
};

function probabilityDelta(a, b) {
  assert.deepEqual(Object.keys(a), Object.keys(b));
  return Math.max(...Object.entries(a).map(([label, value]) => Math.abs(value - b[label])));
}

function compatible(js, reference, name, tolerance) {
  assert.equal(js.prediction, reference.prediction, name);
  const delta = probabilityDelta(js.probabilities, reference.probabilities);
  assert.ok(delta < tolerance, name + ': ' + delta);
  return delta;
}

function ignoreFuture(input, weights, scores, name) {
  const poisoned = {...input, frames: [...input.frames, {t: 999, handler: 'future', players: null}]};
  compatible(predict(poisoned, weights), scores, name + ' causal filtering', 2e-7);
}

let maxFilmDelta = 0;
let currentInput;
for (const [name, [prediction, handler, probabilities]] of Object.entries(filmExpectations)) {
  const input = read('film/' + name + '.input.json');
  const before = JSON.stringify(input);
  const expected = Object.fromEntries(action.labels.map((label, i) => [label, probabilities[i]]));
  const scores = predict(input, action);
  maxFilmDelta = Math.max(maxFilmDelta, compatible(scores, {prediction, probabilities: expected}, name, 2e-7));
  assert.equal(scores.handler, handler);
  assert.equal(scores.horizonSeconds, 1.5);
  assert.equal(scores.inputEndTime, 0);
  ignoreFuture(input, action, scores, name);
  assert.equal(JSON.stringify(input), before);
  currentInput = input;
}

const legacyInput = {
  offense: currentInput.players.slice(0, 5).map(player => player.id),
  defense: currentInput.players.slice(5).map(player => player.id),
  handler: currentInput.frames.at(-1).handler,
  frames: currentInput.frames.map(({t, players}) => ({
    t, players: Object.fromEntries(currentInput.players.map((player, i) => [player.id, players[i]]))
  }))
};
compatible(predict(legacyInput, action), predict(currentInput, action), 'legacy dictionary positions', 2e-7);

// Independent small fixture exposes the hidden ReLU and the softmax on known logits.
const toyMlp = {
  labels: action.labels, mean: action.mean, spread: action.spread,
  layers: [
    {weight: Array.from({length: 93}, () => [0, 0]), bias: [1, -2]},
    {weight: [[.5, 1, 0, -1, 2], [8, 8, 8, 8, 8]], bias: [.5, 0, 0, 0, 0]}
  ]
};
const exp = [1, 1, 0, -1, 2].map(value => Math.exp(value - 2));
const sum = exp.reduce((a, b) => a + b, 0);
compatible(predict(legacyInput, toyMlp), {prediction: 'shot',
  probabilities: Object.fromEntries(action.labels.map((label, i) => [label, exp[i] / sum]))
}, 'small MLP known probabilities', 2e-7);

assert.equal(actionReplays.length, 30);
let maxExactActionDelta = 0, maxActionDisplayDelta = 0, rejectedActionDisplays = 0;
for (const clip of actionReplays) {
  const pair = exactFrames[clip.id];
  assert.ok(pair, 'Missing exact frame pair for ' + clip.id);
  const restored = predict.fromExactReplayFrames(clip, action, pair.priorFrame, pair.cutoffFrame);
  maxExactActionDelta = Math.max(maxExactActionDelta, compatible(restored, clip, clip.id + ' exact pair', 2e-7));
  try {
    const live = predict(clip, action);
    maxActionDisplayDelta = Math.max(maxActionDisplayDelta, probabilityDelta(live.probabilities, clip.probabilities));
  } catch (error) {
    assert.equal(error.message, 'Provide all ten finite court positions in feet.', clip.id);
    rejectedActionDisplays++;
  }
}

assert.ok(patternReplays.length > 30);
let maxPatternDelta = 0;
for (const clip of patternReplays) {
  const scores = predict(clip, patterns);
  maxPatternDelta = Math.max(maxPatternDelta, compatible(scores, clip, clip.id + ' pattern replay', 1e-5));
  assert.equal(scores.handler, clip.handler);
  assert.equal(scores.inputEndTime, clip.cutoffTime);
  assert.equal(scores.horizonSeconds, patterns.horizonSeconds);
  ignoreFuture(clip, patterns, scores, clip.id);
}

const pattern = patternReplays.find(clip => clip.cutoffTime - clip.historyTime > .505);
const patternScores = predict(pattern, patterns);
const laterWithinWindow = {t: pattern.cutoffTime - .5, players: null};
const explicit = {...pattern, frames: [...pattern.frames, laterWithinWindow]};
compatible(predict(explicit, patterns), patternScores, 'recorded history takes precedence', 1e-5);
const livePattern = {...pattern};
delete livePattern.historyTime;
compatible(predict(livePattern, patterns), patternScores, 'live pattern history selection', 1e-5);

console.log(JSON.stringify({
  filmCases: Object.keys(filmExpectations).length,
  actionReplays: actionReplays.length,
  patternReplays: patternReplays.length,
  maxFilmDelta,
  maxExactActionDelta,
  maxActionDisplayDelta,
  rejectedActionDisplays,
  maxPatternDelta
}, null, 2));
