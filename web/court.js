/* Broadcast-style NBA court for observed player positions. */
(function (root) {
  'use strict';

  const WIDTH = 1500, HEIGHT = 800, HALF = 47, RIM = 5.25;
  const WHITE = '#f4f4f4', YELLOW = '#ffdb49', CHARCOAL = '#171717';
  const TAU = 2 * Math.PI;
  const clipCache = new WeakMap(), floorCache = new WeakMap();
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const finitePoint = point => Array.isArray(point) && Number.isFinite(point[0]) && Number.isFinite(point[1]);
  const dataPoint = (frame, player, index) => Array.isArray(frame.players) ? frame.players[index] : frame.players?.[player.id];

  function timeIndex(frames, t) {
    let lo = 0, hi = frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (frames[mid].t <= t) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  function surname(player) {
    const raw = String(player?.name ?? '').replace(/\s+#\s*\d*\s*$/, '').trim();
    if (!raw || /\b(screener|spacer|unidentified|unknown)$/i.test(raw)) return '';
    const words = raw.split(/\s+/);
    if (words.length === 1) return raw;
    const suffix = /^(jr\.?|sr\.?|II|III|IV)$/i.test(words.at(-1)) ? words.pop() : '';
    let last = words.pop();
    while (words.length > 1 && /^(de|del|da|dos|van|von|la|le)$/i.test(words.at(-1))) {
      last = words.pop() + ' ' + last;
    }
    return last + (suffix ? ' ' + suffix : '');
  }

  function settings(clip) {
    const saved = clipCache.get(clip);
    if (saved?.source === clip.frames) return saved;
    const frames = (clip.frames ?? []).filter(f => Number.isFinite(f.t)).slice().sort((a, b) => a.t - b.t);
    const players = Array.isArray(clip.players) ? clip.players
      : [...(Array.isArray(clip.offense) ? clip.offense : []), ...(Array.isArray(clip.defense) ? clip.defense : [])]
          .map((id, i) => ({id: String(id), team: i < 5 ? 'offense' : 'defense'}));
    const at = frames[timeIndex(frames, Number(clip.cutoffTime) || 0)];
    const active = players.find(p => String(p.id) === String(at?.handler ?? clip.handler));
    const attack = at?.offense ?? active?.team ?? (typeof clip.offense === 'string' ? clip.offense : null);
    const xs = players.flatMap((p, i) => {
      const value = at ? dataPoint(at, p, i) : null;
      return p.team === attack && finitePoint(value) ? [value[0]] : [];
    }).sort((a, b) => a - b);
    const ball = finitePoint(at?.ball) ? at.ball[0] : null;
    const reflected = (xs.length ? xs[Math.floor(xs.length / 2)] : ball ?? 24) > 47;
    const scene = {source: clip.frames, frames, players, attack, reflected, names: players.map(surname)};
    clipCache.set(clip, scene);
    return scene;
  }

  function sample(scene, t) {
    const {frames, players} = scene;
    if (!frames.length) return {points: [], frame: {}, ball: null};
    const i = timeIndex(frames, t);
    const a = frames[i], b = frames[Math.min(i + 1, frames.length - 1)];
    const mix = b.t > a.t ? clamp((t - a.t) / (b.t - a.t), 0, 1) : 0;
    function blend(p, q) {
      if (finitePoint(p) && finitePoint(q)) {
        const xy = [p[0] + (q[0] - p[0]) * mix, p[1] + (q[1] - p[1]) * mix];
        if (Number.isFinite(p[2]) && Number.isFinite(q[2])) xy.push(p[2] + (q[2] - p[2]) * mix);
        return xy;
      }
      const nearest = mix < .5 ? p : q;
      return finitePoint(nearest) ? nearest : null;
    }
    return {
      points: players.map((p, index) => blend(dataPoint(a, p, index), dataPoint(b, p, index))),
      frame: mix < .5 ? a : b,
      ball: blend(a.ball, b.ball)
    };
  }

  function world(point, reflected) {
    if (!point) return null;
    return reflected ? [94 - point[0], 50 - point[1], point[2]] : point;
  }

  function chooseDepth(scene, time, points, ball) {
    let extent = 0;
    const scan = point => { if (point) extent = Math.max(extent, point[0]); };
    points.forEach(scan);
    scan(ball);
    // Favor a stable half-court. Look across a short display neighborhood before
    // expanding the framing for tracked players in transition.
    for (const offset of [-.32, .32]) {
      for (const p of sample(scene, time + offset).points) scan(world(p, scene.reflected));
    }
    return extent < HALF - 2.4 ? HALF : clamp(Math.ceil((extent + 2.4) / 4) * 4, HALF, 98);
  }

  function projection(depth) {
    return function project(x, y, z = 0) {
      const longitudinal = clamp(x, -2.8, depth + .25) / depth;
      const perspective = longitudinal * .84 / (1 - longitudinal * .16);
      const spread = 846 + 440 * perspective;
      return [750 + (clamp(y, -3.8, 53.8) - 25) * spread / 50,
        83 + perspective * 661 - z * (4.5 + 1.9 * perspective)];
    };
  }

  function screenPath(ctx, points, color, width, close = false, fill = false) {
    if (!points.length) return;
    ctx.beginPath();
    ctx.moveTo(...points[0]);
    for (let i = 1; i < points.length; i++) ctx.lineTo(...points[i]);
    if (close) ctx.closePath();
    if (fill) {
      ctx.fillStyle = color;
      ctx.fill();
    } else {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    }
  }

  function dot(ctx, x, y, r, fill, stroke, width = 1) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, TAU);
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.lineWidth = width;
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }
  }

  function paintFloor(ctx, depth) {
    const project = projection(depth);
    const farEnd = Math.min(94, depth);
    const border = [[0, 0], [0, 50], [farEnd, 50], [farEnd, 0]].map(p => project(...p));
    const worldPath = (p, color, width, close, fill) =>
      screenPath(ctx, p.map(q => project(...q)), color, width, close, fill);
    function curve(x, y, radius, a, b, color, width, steps = 38) {
      const points = [];
      for (let j = 0; j <= steps; j++) {
        const angle = a + (b - a) * j / steps;
        points.push([x + radius * Math.cos(angle), y + radius * Math.sin(angle)]);
      }
      worldPath(points, color, width);
    }

    const backdrop = ctx.createLinearGradient(0, 0, 0, HEIGHT);
    backdrop.addColorStop(0, '#171717');
    backdrop.addColorStop(1, '#0e0e0e');
    ctx.fillStyle = backdrop;
    ctx.fillRect(0, 0, WIDTH, HEIGHT);
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(...border[0]);
    for (const p of border.slice(1)) ctx.lineTo(...p);
    ctx.closePath();
    ctx.clip();

    const stain = ctx.createLinearGradient(0, 78, 0, HEIGHT - 45);
    stain.addColorStop(0, '#393939');
    stain.addColorStop(.46, '#333333');
    stain.addColorStop(1, '#292929');
    ctx.fillStyle = stain;
    ctx.fillRect(0, 0, WIDTH, HEIGHT);

    // Deterministic staggered board joints and thin lengthwise grain.
    let seed = 26677;
    const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
    for (let column = 0; column < 33; column++) {
      const y = column * 50 / 33, endY = (column + 1) * 50 / 33;
      for (let x = -rand() * 9; x < farEnd;) {
        const endX = x + 4.5 + rand() * 6.8, a = Math.max(0, x), b = Math.min(farEnd, endX);
        const tone = rand() < .52 ? '255,255,255' : '0,0,0';
        worldPath([[a, y], [b, y], [b, endY], [a, endY]],
          'rgba(' + tone + ',' + (.017 + rand() * .032) + ')', 1, true, true);
        if (x > 0) worldPath([[x, y], [x, endY]], 'rgba(0,0,0,.16)', .7);
        const grainY = y + rand() * (endY - y);
        const grainX = a + (b - a) * rand();
        worldPath([[grainX, grainY], [Math.min(b, grainX + 1.2 + rand() * 2.2), grainY]],
          'rgba(255,255,255,.045)', .55);
        x = endX;
      }
      if (column) worldPath([[0, y], [farEnd, y]], 'rgba(0,0,0,.14)', .7);
    }

    function halfCourt(flip = false) {
      const line = 'rgba(244,244,244,.54)', subtle = 'rgba(244,244,244,.34)';
      const x = value => flip ? 94 - value : value;
      const turn = coords => coords.map(([dx, dy]) => [x(dx), dy]);
      worldPath(turn([[0, 17], [19, 17], [19, 33], [0, 33]]), 'rgba(10,10,10,.25)', 1, true, true);
      worldPath(turn([[0, 17], [19, 17], [19, 33], [0, 33]]), line, 1.45);
      const from = flip ? Math.PI / 2 : -Math.PI / 2;
      const to = from + Math.PI;
      curve(x(19), 25, 6, from, to, line, 1.45);
      ctx.setLineDash([6, 6]);
      curve(x(19), 25, 6, to, to + Math.PI, subtle, 1.2);
      ctx.setLineDash([]);
      curve(x(RIM), 25, 4, from, to, subtle, 1.20, 26);
      worldPath(turn([[4, 21], [RIM, 21]]), subtle, 1.20);
      worldPath(turn([[4, 29], [RIM, 29]]), subtle, 1.20);

      const radius = 23.75, angle = Math.asin(22 / radius);
      const join = RIM + Math.sqrt(radius ** 2 - 22 ** 2);
      worldPath(turn([[0, 3], [join, 3]]), line, 1.45);
      worldPath(turn([[0, 47], [join, 47]]), line, 1.45);
      curve(x(RIM), 25, radius, flip ? Math.PI - angle : -angle,
        flip ? Math.PI + angle : angle, line, 1.45, 64);
      for (const lane of [17, 33]) {
        for (const dx of [7, 8, 11, 14]) {
          worldPath(turn([[dx, lane], [dx, lane + (lane < 25 ? -.65 : .65)]]), subtle, 1);
        }
      }
      for (const sideline of [0, 50]) {
        worldPath(turn([[28, sideline], [28, sideline + (sideline ? -2 : 2)]]), subtle, 1.2);
      }
    }
    halfCourt();
    worldPath([[47, 0], [47, 50]], 'rgba(244,244,244,.48)', 1.45);
    curve(47, 25, 6, 0, TAU, 'rgba(244,244,244,.43)', 1.38);
    if (depth > 52) halfCourt(true);
    ctx.restore();
    screenPath(ctx, border, 'rgba(244,244,244,.55)', 1.5, true);

    // Hoop at its regulation position and height, with a white backboard and net.
    const [rx, ry] = project(RIM, 25, 10);
    const [, floorY] = project(RIM, 25);
    const [backX, backY] = project(4, 25, 10.65);
    const [side] = project(4, 28, 10.65);
    const board = side - backX;
    ctx.fillStyle = 'rgba(18,18,18,.32)';
    ctx.beginPath();
    ctx.ellipse(rx, floorY, 25, 5, 0, 0, TAU);
    ctx.fill();
    ctx.strokeStyle = 'rgba(244,244,244,.57)';
    ctx.lineWidth = 1.25;
    ctx.strokeRect(backX - board, backY - 12, 2 * board, 19);
    ctx.strokeRect(backX - 10, backY - 4, 20, 10);
    const r = board * .27;
    for (let i = -2; i <= 2; i++) {
      screenPath(ctx, [[rx + i * r / 2, ry + 1], [rx + i * r / 3, ry + 10]],
        'rgba(244,244,244,.36)', .72);
    }
    ctx.beginPath();
    ctx.ellipse(rx, ry, r, r * .25, 0, 0, TAU);
    ctx.strokeStyle = WHITE;
    ctx.lineWidth = 1.45;
    ctx.stroke();
  }

  function backing(canvas, ctx, depth) {
    let cached = floorCache.get(canvas);
    if (!cached || cached.depth !== depth) {
      try {
        let surface = cached?.surface;
        if (!surface) {
          if (typeof OffscreenCanvas !== 'undefined') surface = new OffscreenCanvas(WIDTH, HEIGHT);
          else if (canvas.ownerDocument) surface = canvas.ownerDocument.createElement('canvas');
          else surface = new canvas.constructor(WIDTH, HEIGHT);
          surface.width = WIDTH;
          surface.height = HEIGHT;
        }
        const outside = surface.getContext('2d');
        paintFloor(outside, depth);
        cached = {surface, depth};
        floorCache.set(canvas, cached);
      } catch {
        paintFloor(ctx, depth);
        return;
      }
    }
    ctx.drawImage(cached.surface, 0, 0);
  }

  function paintTrails(ctx, scene, time, project, points, team, handler) {
    const history = [];
    for (let i = 7; i >= 1; i--) {
      const t = time - i * .13;
      if (t >= scene.frames[0].t) history.push(sample(scene, t).points.map(p => world(p, scene.reflected)));
    }
    history.push(points);
    for (const [i, player] of scene.players.entries()) {
      const active = String(player.id) === handler;
      const offense = player.team === team;
      for (let j = 1; j < history.length; j++) {
        const a = history[j - 1][i], b = history[j][i];
        if (!a || !b) continue;
        const opacity = (.12 + .58 * j / history.length) * (active ? 1 : offense ? .62 : .44);
        ctx.globalAlpha = opacity;
        screenPath(ctx, [project(a[0], a[1]), project(b[0], b[1])],
          active ? YELLOW : offense ? '#f1f1f1' : '#b0b0b0', active ? 2.65 : offense ? 2.0 : 1.7);
      }
    }
    ctx.globalAlpha = 1;
  }

  function paintNames(ctx, markers, scene, handler, team) {
    ctx.font = 'bold 24px Arial, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const labels = [];
    const people = markers.filter(p => p.player.team === team && scene.names[p.index]);
    people.sort((a, b) => Number(b.id === handler) - Number(a.id === handler) || a.y - b.y);
    for (const point of people) {
      const active = point.id === handler;
      const name = scene.names[point.index];
      const half = ctx.measureText(name).width / 2 + 7;
      const offsets = [[0, -34], [0, 35], [half + 19, 0], [-half - 19, 0],
        [36, -40], [-36, -40], [38, 41], [-38, 41], [0, -62], [0, 64],
        [70, -30], [-70, -30], [70, 30], [-70, 30]];
      let tag;
      for (const [dx, dy] of offsets) {
        const x = clamp(point.x + dx, half + 16, WIDTH - half - 16);
        const y = clamp(point.y + dy, 17, HEIGHT - 17);
        const box = {left: x - half, right: x + half, top: y - 14, bottom: y + 14};
        if (labels.some(l => l.right > box.left - 5 && l.left < box.right + 5
          && l.bottom > box.top - 3 && l.top < box.bottom + 3)) continue;
        if (markers.some(m => m.x + m.radius + 3 > box.left && m.x - m.radius - 3 < box.right
          && m.y + m.radius + 3 > box.top && m.y - m.radius - 3 < box.bottom)) continue;
        tag = {x, y, ...box};
        break;
      }
      if (!tag) continue;
      labels.push(tag);
      const dx = tag.x - point.x, dy = tag.y - point.y, length = Math.hypot(dx, dy);
      if (length > 44) {
        const tx = point.x + dx / length * (point.radius + 3);
        const ty = point.y + dy / length * (point.radius + 3);
        screenPath(ctx, [[tx, ty], [point.x + dx * .70, point.y + dy * .70]],
          active ? 'rgba(255,219,73,.65)' : 'rgba(255,255,255,.45)', 1.05);
      }
      ctx.lineWidth = 5;
      ctx.strokeStyle = 'rgba(12,12,12,.92)';
      ctx.strokeText(name, tag.x, tag.y);
      ctx.fillStyle = active ? YELLOW : WHITE;
      ctx.fillText(name, tag.x, tag.y);
    }
  }

  function drawCourt(canvas, clip, time, options = {}) {
    const ctx = canvas.getContext('2d');
    if (!ctx || !clip || !canvas.width || !canvas.height) return;
    const scene = settings(clip);
    const t = Number.isFinite(time) ? time : (Number(clip.cutoffTime) || 0);
    const current = sample(scene, t);
    const points = current.points.map(p => world(p, scene.reflected));
    const ball = world(current.ball, scene.reflected);
    const bound = chooseDepth(scene, t, points, ball);
    const project = projection(bound);
    const id = Object.hasOwn(current.frame, 'handler') ? current.frame.handler : clip.handler;
    const handler = id === undefined || id === null ? null : String(id);
    const controlled = scene.players.find(p => String(p.id) === handler);
    const team = current.frame.offense ?? controlled?.team ?? scene.attack;
    const markers = [];
    for (const [index, p] of points.entries()) {
      if (!p) continue;
      const [x, y] = project(p[0], p[1]);
      const player = scene.players[index];
      const isMain = String(player.id) === handler;
      const radius = (isMain ? 15 : player.team === team ? 12.2 : 10.8) * (.87 + .19 * clamp(p[0] / bound, 0, 1));
      markers.push({x, y, radius, player, index, id: String(player.id)});
    }

    ctx.save();
    try {
      ctx.setTransform(canvas.width / WIDTH, 0, 0, canvas.height / HEIGHT, 0, 0);
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.setLineDash([]);
      backing(canvas, ctx, bound);
      if (options.trails !== false && scene.frames.length) paintTrails(ctx, scene, t, project, points, team, handler);

      markers.sort((a, b) => a.y - b.y);
      for (const p of markers) {
        const active = p.id === handler, offense = p.player.team === team;
        if (active) {
          dot(ctx, p.x, p.y, p.radius + 4.2, 'rgba(255,219,73,.12)', YELLOW, 1.45);
          dot(ctx, p.x, p.y, p.radius, YELLOW, '#1b1b1b', 1.9);
        } else if (offense) {
          dot(ctx, p.x, p.y, p.radius, WHITE, '#141414', 2.15);
        } else {
          dot(ctx, p.x, p.y, p.radius, CHARCOAL, '#c5c5c5', 1.8);
        }
      }

      if (ball) {
        const [x, ground] = project(ball[0], ball[1]);
        const [bx, by] = project(ball[0], ball[1], clamp(Number.isFinite(ball[2]) ? ball[2] : 0, 0, 28));
        dot(ctx, x, ground, 3.3, 'rgba(5,5,5,.56)');
        dot(ctx, bx, by, 6.5, YELLOW, '#161616', 1.5);
      }
      if (options.names !== false) paintNames(ctx, markers, scene, handler, team);
    } finally {
      ctx.restore();
    }
  }

  root.drawCourt = drawCourt;
})(typeof window === 'undefined' ? globalThis : window);
