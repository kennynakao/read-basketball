/* Causal, position-only inference matching src/forecast.py and src/patterns.py. */
(function (root) {
  'use strict';

  const ACTION_LABELS = ['other', 'pass', 'drive', 'screen', 'shot'];
  const PATTERN_LABELS = ['other', 'handoff', 'screen', 'give_and_go', 'kick_out', 'reversal'];
  const HORIZON_SECONDS = 1.5;
  const FEATURE_COUNT = 93;
  const RIM_X = 5.25;
  const RIM_Y = 25;

  const norm = (x, y) => Math.sqrt(x * x + y * y);
  const clamp = (value, minimum, maximum) => Math.max(minimum, Math.min(maximum, value));
  const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;

  function floor(frame, ids, strictBounds) {
    const source = frame.players;
    const positions = Array.isArray(source) ? source : ids.map(id => source?.[id]);
    const valid = Array.isArray(positions) && positions.length === 10
      && positions.every(point => Array.isArray(point) && point.length === 2
        && Number.isFinite(point[0]) && Number.isFinite(point[1])
        && (!strictBounds || (point[0] >= -2 && point[0] <= 96 && point[1] >= -2 && point[1] <= 52)));
    if (!valid) throw new Error('Provide all ten finite court positions in feet.');
    return positions;
  }

  function features(current, previous, teams, owner, dt) {
    const offense = [], defense = [];
    for (const [i, team] of teams.entries()) {
      (team === teams[owner] ? offense : defense).push(i);
    }
    if (offense.length !== 5 || defense.length !== 5) {
      throw new Error('A forecast needs two five-player lineups.');
    }

    const reflectX = offense.map(i => current[i][0]).sort((a, b) => a - b)[2] > 47;
    const reflectY = current[owner][1] > 25;
    const orient = ([x, y]) => [reflectX ? 94 - x : x, reflectY ? 50 - y : y];
    const now = current.map(orient), past = previous.map(orient);
    const velocity = now.map(([x, y], i) => [(x - past[i][0]) / dt, (y - past[i][1]) / dt]);
    const [px, py] = now[owner];
    const [hx, hy] = velocity[owner];
    const rim = now.map(([x, y]) => norm(x - RIM_X, y - RIM_Y));
    const advance = past.map(([x, y], i) => (norm(x - RIM_X, y - RIM_Y) - rim[i]) / dt);
    const fromHandler = now.map(([x, y]) => norm(x - px, y - py));
    const distances = now.map(([x, y]) => now.map(([a, b]) => norm(x - a, y - b)));
    const nearestDefender = distances.map(row => defense.reduce(
      (best, i) => row[i] < row[best] ? i : best
    ));
    const gap = distances.map((row, i) => row[nearestDefender[i]]);
    const byDistance = (a, b) => fromHandler[a] - fromHandler[b] || a - b;
    const others = offense.filter(i => i !== owner);
    const sameTeamX = offense.map(i => now[i][0]), sameTeamY = offense.map(i => now[i][1]);
    const teammateRim = others.map(i => rim[i]);
    const row = [
      px, py, rim[owner], hx, hy, norm(hx, hy), advance[owner], gap[owner],
      Math.max(...sameTeamX) - Math.min(...sameTeamX),
      Math.max(...sameTeamY) - Math.min(...sameTeamY),
      mean(teammateRim), Math.min(...teammateRim), mean(others.map(i => gap[i])),
      teammateRim.filter(value => value < 12).length,
      teammateRim.filter(value => value > 22).length
    ];

    for (const i of defense.slice().sort(byDistance).slice(0, 3)) {
      row.push(
        now[i][0] - px, now[i][1] - py, fromHandler[i], ...velocity[i],
        (norm(past[i][0] - past[owner][0], past[i][1] - past[owner][1]) - fromHandler[i]) / dt
      );
    }
    for (const i of others.sort(byDistance)) {
      const [x, y] = now[i];
      const dx = x - px, dy = y - py;
      const denom = Math.max(fromHandler[i], 0.4);
      const axisX = dx / denom, axisY = dy / denom;
      let lane = Infinity;
      for (const k of defense) {
        const [a, b] = now[k];
        const fraction = clamp(((a - px) * axisX + (b - py) * axisY) / denom, .09, .91);
        lane = Math.min(lane, norm(a - (px + fraction * dx), b - (py + fraction * dy)));
      }
      const closest = nearestDefender[i];
      row.push(
        dx, dy, fromHandler[i], rim[i], y, ...velocity[i], advance[i], gap[i], lane,
        Math.min(...offense.filter(k => k !== i).map(k => distances[i][k])),
        hx * axisX + hy * axisY, norm(...velocity[i]), fromHandler[closest], norm(...velocity[closest])
      );
    }
    return row.map(Math.fround);
  }

  function isPatternModel(weights) {
    return weights.labels?.length === PATTERN_LABELS.length
      && PATTERN_LABELS.every((label, i) => weights.labels[i] === label);
  }

  function forward(row, weights, labels) {
    const {mean: center, spread, layers} = weights;
    if (center?.length !== FEATURE_COUNT || spread?.length !== FEATURE_COUNT
        || !Array.isArray(layers) || layers.length === 0
        || center.some(value => !Number.isFinite(value))
        || spread.some(value => !Number.isFinite(value) || value <= 0)) {
      throw new Error('Invalid action model weights.');
    }
    let values = row.map((value, i) => clamp((value - center[i]) / spread[i], -6, 6));
    for (const [index, layer] of layers.entries()) {
      if (!Array.isArray(layer.weight) || layer.weight.length !== values.length
          || !Array.isArray(layer.bias) || layer.bias.length === 0) {
        throw new Error('Invalid action model layer dimensions.');
      }
      const output = Array(layer.bias.length).fill(0);
      for (let i = 0; i < values.length; i++) {
        const weightsForInput = layer.weight[i];
        if (weightsForInput?.length !== output.length) {
          throw new Error('Invalid action model layer dimensions.');
        }
        for (let j = 0; j < output.length; j++) output[j] += values[i] * weightsForInput[j];
      }
      for (let j = 0; j < output.length; j++) output[j] += layer.bias[j];
      values = index < layers.length - 1 ? output.map(value => Math.max(0, value)) : output;
    }
    if (values.length !== labels.length || !values.every(Number.isFinite)) {
      throw new Error('Invalid action model scores.');
    }
    const highest = Math.max(...values);
    const exponents = values.map(value => Math.exp(value - highest));
    const total = exponents.reduce((sum, score) => sum + score, 0);
    return exponents.map(score => score / total);
  }

  function lineup(doc, current) {
    const listed = Array.isArray(doc.players);
    const ids = listed ? doc.players.map(player => String(player.id)) : [...doc.offense, ...doc.defense].map(String);
    const teams = listed ? doc.players.map(player => String(player.team)) : [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
    const handler = String(Object.hasOwn(current, 'handler') ? current.handler : doc.handler);
    if (!ids.includes(handler) || new Set(ids).size !== 10) {
      throw new Error('Provide an observed cutoff handler and ten unique player IDs.');
    }
    return {ids, teams, handler};
  }

  function predictFromPair(doc, weights, previous, current, strictBounds = true) {
    const cut = Number(doc.cutoffTime ?? 0);
    if (!current || !previous || !Number.isFinite(cut) || !Number.isFinite(current.t)
        || current.t > cut || cut - current.t > .15) {
      throw new Error('Provide a current frame and at least one earlier frame.');
    }
    const dt = current.t - previous.t;
    if (!Number.isFinite(previous.t) || dt < .30 || dt > .95) {
      throw new Error('Prediction history must be 0.30–0.95 seconds.');
    }
    const {ids, teams, handler} = lineup(doc, current);
    const row = features(floor(current, ids, strictBounds), floor(previous, ids, strictBounds),
      teams, ids.indexOf(handler), dt);
    const labels = isPatternModel(weights) ? PATTERN_LABELS : ACTION_LABELS;
    const probabilities = forward(row, weights, labels);
    const best = probabilities.reduce((index, value, i) => value > probabilities[index] ? i : index, 0);
    return {
      horizonSeconds: HORIZON_SECONDS,
      prediction: labels[best],
      probabilities: Object.fromEntries(labels.map((label, i) => [label, probabilities[i]])),
      handler,
      inputEndTime: current.t
    };
  }

  function READpredict(doc, weights) {
    const cut = Number(doc.cutoffTime ?? 0);
    const frames = doc.frames.filter(frame => Number.isFinite(frame.t) && frame.t <= cut)
      .slice().sort((a, b) => a.t - b.t);
    if (frames.length < 2) throw new Error('Provide a current frame and at least one earlier frame.');
    const current = frames[frames.length - 1];
    if (isPatternModel(weights)) {
      const first = current.t - .65 - 1e-9, last = current.t - .5 + 1e-9;
      const past = frames.filter(frame => frame.t >= first && frame.t <= last);
      const recorded = doc.historyTime;
      let prior = past[past.length - 1];
      // A published replay retains its exact training prior. A live read instead
      // uses the newest eligible frame at least half a second before the cutoff.
      if (Number.isFinite(recorded) && recorded >= first && recorded <= last) {
        prior = past.find(frame => Math.abs(frame.t - recorded) <= 1e-9);
        if (!prior) throw new Error('The recorded historyTime does not match an earlier frame.');
      }
      if (!prior) throw new Error('Provide a snapshot 0.50 to 0.65 seconds before the current frame.');
      return predictFromPair(doc, weights, prior, current, false);
    }
    let previous = frames[0];
    for (let i = 1; i < frames.length - 1; i++) {
      if (Math.abs(current.t - .5 - frames[i].t) < Math.abs(current.t - .5 - previous.t)) previous = frames[i];
    }
    return predictFromPair(doc, weights, previous, current);
  }

  // Training used the original frame at or before cutoff minus .5 s. Replay display
  // resampling and rounding can drop that frame or alter the motion features.
  // The archived benchmark retained finite tracking points beyond the live input bounds.
  READpredict.fromExactReplayFrames = (doc, weights, priorFrame, cutoffFrame) =>
    predictFromPair(doc, weights, priorFrame, cutoffFrame, false);

  root.READpredict = READpredict;
})(typeof window === 'undefined' ? globalThis : window);
