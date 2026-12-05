// Browser editor for fin: generate, rig, animate, pose and export humanoid outlines.

import {
  createCharacter,
  Character,
  PARAM_DEFS,
  PRESET_NAMES,
  STYLES,
  STYLE_NAMES,
  resolveParams,
  resolveStyle,
  svgAnimation,
  svgFrame,
  rigJSON,
  exportGLB,
} from '../src/index.js';
import { Pose, Controls } from '../src/skeleton.js';
import { drawCharacter, drawSkeleton, drawWireframe, drawWeights, drawHandles, outlinePath } from '../src/render.js';
import { defaultLineWidth } from '../src/style.js';
import { renderSpriteSheet } from '../src/export/spritesheet.js';
import { zipFiles } from '../src/export/zip.js';

{
  const $ = (id) => document.getElementById(id);
  const STORE = 'fin-rigger-v1';
  const OVERLAYS = [
    ['skeleton', 'Skeleton', true],
    ['handles', 'Handles', true],
    ['onion', 'Onion skin', true],
    ['ground', 'Ground', true],
    ['mesh', 'Mesh', false],
    ['weights', 'Weights', false],
  ];
  const DEFAULT_CLIP = { side: 'walk', front: 'jumping_jacks' };
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const label = (name) => name.replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase());

  const state = {
    view: 'side',
    preset: 'average',
    seed: '',
    params: resolveParams({ preset: 'average' }).params,
    clip: 'walk',
    playing: !reduceMotion,
    speed: 1,
    time: 0,
    style: 'layered',
    line: 1,
    colors: {},
    overlays: Object.fromEntries(OVERLAYS.map(([k, , v]) => [k, v])),
    overrides: {},
  };

  // ------------------------------------------------------------------ state io
  const persisted = () => ({
    view: state.view,
    preset: state.preset,
    seed: state.seed,
    params: state.params,
    clip: state.clip,
    speed: state.speed,
    style: state.style,
    line: state.line,
    colors: state.colors,
    overlays: state.overlays,
  });
  let saveTimer = 0;
  const remember = () => {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      try {
        localStorage.setItem(STORE, JSON.stringify(persisted()));
      } catch {
        /* storage unavailable */
      }
    }, 300);
  };
  const restore = (saved) => {
    if (!saved || typeof saved !== 'object') return;
    if (saved.view === 'side' || saved.view === 'front') state.view = saved.view;
    if (PRESET_NAMES.includes(saved.preset)) state.preset = saved.preset;
    if (typeof saved.seed === 'string') state.seed = saved.seed.slice(0, 40);
    if (saved.params && typeof saved.params === 'object') state.params = resolveParams({ params: { ...state.params, ...saved.params } }).params;
    if (typeof saved.clip === 'string') state.clip = saved.clip;
    if ([0.25, 0.5, 1, 1.5, 2].includes(saved.speed)) state.speed = saved.speed;
    if (STYLE_NAMES.includes(saved.style)) state.style = saved.style;
    if (Number.isFinite(saved.line)) state.line = Math.min(3, Math.max(0, saved.line));
    if (saved.colors && typeof saved.colors === 'object') {
      for (const k of ['fill', 'stroke']) if (/^#[0-9a-f]{6}$/i.test(saved.colors[k] || '')) state.colors[k] = saved.colors[k];
    }
    if (saved.overlays) for (const [k] of OVERLAYS) if (typeof saved.overlays[k] === 'boolean') state.overlays[k] = saved.overlays[k];
  };

  // ----------------------------------------------------------------- character
  let ch;
  let pose;
  let fromPose;
  let blendPose;
  let ghostPose;
  let controls;
  let shown; // pose drawn this frame
  let clipBounds = new Map();
  let snapView = true;
  let fade = null;

  function build() {
    ch = createCharacter({ view: state.view, params: state.params });
    ch.preset = state.preset;
    ch.seed = state.seed || null;
    pose = new Pose(ch.skeleton);
    fromPose = new Pose(ch.skeleton);
    blendPose = new Pose(ch.skeleton);
    ghostPose = new Pose(ch.skeleton);
    controls = new Controls(ch);
    shown = pose;
    fade = null;
    if (!ch.clips.has(state.clip)) state.clip = DEFAULT_CLIP[state.view];
    // framing per clip, always including the standing figure so the scale stays familiar
    const restB = ch.clipBounds('rest', 1);
    clipBounds = new Map(
      ch.clipNames.map((name) => {
        const cb = ch.clipBounds(name, 10);
        return [name, [Math.min(cb[0], restB[0]), Math.min(cb[1], 0), Math.max(cb[2], restB[2]), Math.max(cb[3], restB[3])]];
      }),
    );
    snapView = true;
    renderClips();
    renderStats();
  }

  let buildQueued = false;
  function scheduleBuild() {
    if (buildQueued) return;
    buildQueued = true;
    requestAnimationFrame(() => {
      buildQueued = false;
      build();
      remember();
    });
  }

  function setParamsFromPreset() {
    const r = resolveParams({ preset: state.preset, seed: state.seed || undefined });
    state.params = r.params;
    syncSliders();
  }

  // ------------------------------------------------------------------- header
  const viewButtons = [...document.querySelectorAll('#view button')];
  function syncView() {
    for (const b of viewButtons) b.setAttribute('aria-checked', String(b.dataset.view === state.view));
  }
  for (const b of viewButtons) {
    b.addEventListener('click', () => {
      if (state.view === b.dataset.view) return;
      state.view = b.dataset.view;
      state.overrides = {};
      syncView();
      build();
      renderVariations();
      remember();
    });
  }

  const presetSel = $('preset');
  presetSel.innerHTML = PRESET_NAMES.map((p) => `<option value="${p}">${label(p)}</option>`).join('');
  presetSel.addEventListener('change', () => {
    state.preset = presetSel.value;
    setParamsFromPreset();
    build();
    renderVariations();
    remember();
  });

  const seedInput = $('seed');
  seedInput.addEventListener('change', () => {
    state.seed = seedInput.value.trim().slice(0, 40);
    setParamsFromPreset();
    build();
    renderVariations();
    remember();
  });

  $('random').addEventListener('click', randomFigure);
  function randomFigure() {
    state.seed = Math.random().toString(36).slice(2, 7);
    const r = resolveParams({ seed: state.seed });
    state.preset = r.preset;
    state.params = r.params;
    presetSel.value = state.preset;
    seedInput.value = state.seed;
    syncSliders();
    build();
    renderVariations();
    remember();
  }

  // ------------------------------------------------------------------ sliders
  const sliders = $('sliders');
  {
    let html = '';
    let group = '';
    for (const d of PARAM_DEFS) {
      if (d.group !== group) {
        group = d.group;
        html += `<div class="group-title">${group}</div>`;
      }
      html += `<div class="slider"><label for="p-${d.key}">${d.label}</label><output id="o-${d.key}"></output><input type="range" id="p-${d.key}" data-key="${d.key}" min="${d.min}" max="${d.max}" step="${d.step}"></div>`;
    }
    sliders.innerHTML = html;
  }
  const fmtParam = (d, v) => (d.unit ? `${v.toFixed(2)} ${d.unit}` : d.key === 'headsTall' ? v.toFixed(1) : `${Math.round(v * 100)}%`);
  function syncSliders() {
    for (const d of PARAM_DEFS) {
      $(`p-${d.key}`).value = state.params[d.key];
      $(`o-${d.key}`).textContent = fmtParam(d, state.params[d.key]);
    }
  }
  sliders.addEventListener('input', (e) => {
    const key = e.target.dataset.key;
    if (!key) return;
    const d = PARAM_DEFS.find((p) => p.key === key);
    state.params[key] = Number(e.target.value);
    $(`o-${key}`).textContent = fmtParam(d, state.params[key]);
    scheduleBuild();
  });
  $('reset').addEventListener('click', () => {
    setParamsFromPreset();
    build();
    remember();
  });

  // -------------------------------------------------------------------- clips
  const clipsEl = $('clips');
  function renderClips() {
    clipsEl.innerHTML = ch.clipNames
      .map((c) => `<button type="button" role="tab" data-clip="${c}" aria-selected="${c === state.clip}">${label(c)}</button>`)
      .join('');
  }
  clipsEl.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-clip]');
    if (b) setClip(b.dataset.clip);
  });
  function setClip(name) {
    if (!ch.clips.has(name)) return;
    if (name !== state.clip) {
      fromPose.copyFrom(shown);
      fade = { start: performance.now(), dur: 250 };
    }
    state.clip = name;
    state.time = 0;
    for (const b of clipsEl.querySelectorAll('button')) b.setAttribute('aria-selected', String(b.dataset.clip === name));
    renderStats();
    remember();
  }

  // ---------------------------------------------------------------- transport
  const playBtn = $('play');
  const PLAY = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11l9.5-5.5z"/></svg>';
  const PAUSE = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>';
  function syncPlay() {
    playBtn.innerHTML = state.playing ? PAUSE : PLAY;
    playBtn.setAttribute('aria-label', state.playing ? 'Pause' : 'Play');
  }
  playBtn.addEventListener('click', () => {
    state.playing = !state.playing;
    syncPlay();
  });
  const scrub = $('scrub');
  let scrubbing = false;
  scrub.addEventListener('pointerdown', () => (scrubbing = true));
  scrub.addEventListener('pointerup', () => (scrubbing = false));
  scrub.addEventListener('input', () => {
    const clip = ch.clip(state.clip);
    state.time = (Number(scrub.value) / 1000) * clip.duration;
    state.playing = false;
    syncPlay();
  });
  const speedSel = $('speed');
  speedSel.addEventListener('change', () => {
    state.speed = Number(speedSel.value);
    remember();
  });

  /** Clip time for the global clock; one-shot clips hold their last frame briefly, then replay. */
  function clipTime(clip, time) {
    if (clip.loop) return ((time % clip.duration) + clip.duration) % clip.duration;
    const cycle = clip.duration + 0.7;
    return Math.min(((time % cycle) + cycle) % cycle, clip.duration);
  }

  // ------------------------------------------------------------------ display
  const styleSel = $('style');
  styleSel.innerHTML = STYLE_NAMES.map((s) => `<option value="${s}">${STYLES[s].label}</option>`).join('');
  const fillIn = $('fill');
  const strokeIn = $('stroke');
  function syncDisplay() {
    styleSel.value = state.style;
    $('line').value = state.line;
    const st = resolveStyle(state.style, state.colors);
    fillIn.value = st.fill;
    strokeIn.value = st.stroke || '#16181d';
    strokeIn.disabled = !st.stroke;
  }
  styleSel.addEventListener('change', () => {
    state.style = styleSel.value;
    state.colors = {};
    syncDisplay();
    remember();
  });
  $('line').addEventListener('input', (e) => {
    state.line = Number(e.target.value);
    remember();
  });
  fillIn.addEventListener('input', () => {
    state.colors.fill = fillIn.value;
    remember();
  });
  strokeIn.addEventListener('input', () => {
    state.colors.stroke = strokeIn.value;
    remember();
  });
  const overlaysEl = $('overlays');
  overlaysEl.innerHTML = OVERLAYS.map(([k, l]) => `<label><input type="checkbox" id="ov-${k}" data-ov="${k}"> ${l}</label>`).join('');
  overlaysEl.addEventListener('change', (e) => {
    const k = e.target.dataset.ov;
    if (!k) return;
    state.overlays[k] = e.target.checked;
    remember();
  });
  const syncOverlays = () => OVERLAYS.forEach(([k]) => ($(`ov-${k}`).checked = state.overlays[k]));
  const renderOpts = () => ({ style: state.style, colors: state.colors, lineWidth: defaultLineWidth(ch) * state.line });

  // -------------------------------------------------------------------- stage
  const stage = $('stage');
  const canvas = $('canvas');
  const ctx = canvas.getContext('2d');
  const note = $('sheet-note');
  let W = 0;
  let H = 0;
  let dpr = 1;
  let view = { scale: 100, ox: 0, oy: 0 };
  const resize = () => {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = stage.clientWidth;
    H = stage.clientHeight;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    snapView = true;
  };
  const stageObserver = new ResizeObserver(resize);
  stageObserver.observe(stage);

  /** Frame the current clip; eases between clips so the camera never jumps. */
  function computeView(dt) {
    const [x0, lo, x1, y1] = clipBounds.get(state.clip);
    const top = 0.08 * H;
    const avail = H * 0.8;
    const scale = Math.min((W * 0.84) / Math.max(x1 - x0, 0.1), avail / Math.max(y1 - lo, 0.1));
    const used = (y1 - lo) * scale;
    const target = { scale, ox: W / 2 - ((x0 + x1) / 2) * scale, oy: top + (avail - used) / 2 + y1 * scale };
    const k = snapView || reduceMotion ? 1 : 1 - Math.exp(-dt * 6);
    snapView = false;
    view = { scale: view.scale + (target.scale - view.scale) * k, ox: view.ox + (target.ox - view.ox) * k, oy: view.oy + (target.oy - view.oy) * k };
  }

  function drawPaper(clip) {
    ctx.fillStyle = '#fdfdfb';
    ctx.fillRect(0, 0, W, H);
    // metre grid in non-photo blue, registered to the ground origin
    const s = view.scale * 0.1;
    if (s > 6) {
      ctx.lineWidth = 1;
      const x0 = view.ox % s;
      const y0 = view.oy % s;
      for (let k = 0, x = x0; x < W; x += s, k++) {
        const major = Math.round((x - view.ox) / s) % 5 === 0;
        ctx.strokeStyle = major ? 'rgba(61,143,208,0.22)' : 'rgba(61,143,208,0.1)';
        ctx.beginPath();
        ctx.moveTo(Math.round(x) + 0.5, 0);
        ctx.lineTo(Math.round(x) + 0.5, H);
        ctx.stroke();
      }
      for (let y = y0; y < H; y += s) {
        const major = Math.round((view.oy - y) / s) % 5 === 0;
        ctx.strokeStyle = major ? 'rgba(61,143,208,0.22)' : 'rgba(61,143,208,0.1)';
        ctx.beginPath();
        ctx.moveTo(0, Math.round(y) + 0.5);
        ctx.lineTo(W, Math.round(y) + 0.5);
        ctx.stroke();
      }
    }
    // peg bar holes, as on animation paper
    ctx.fillStyle = '#e4e7ec';
    const cx = W / 2;
    ctx.beginPath();
    ctx.arc(cx - 70, 16, 6, 0, Math.PI * 2);
    ctx.arc(cx + 70, 16, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.roundRect(cx - 16, 10, 32, 12, 6);
    ctx.fill();
    // ground with distance ticks that move at the clip's speed
    const gy = Math.round(view.oy) + 0.5;
    ctx.strokeStyle = '#8b939e';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(W, gy);
    ctx.stroke();
    const step = 0.25 * view.scale;
    const shift = state.overlays.ground && clip.speed ? ((state.time * clip.speed * view.scale) % step) : 0;
    ctx.beginPath();
    for (let x = (view.ox - shift) % step; x < W; x += step) {
      ctx.moveTo(x, gy);
      ctx.lineTo(x - 7, gy + 9);
    }
    ctx.stroke();
  }

  function drawGhosts(clip, t) {
    const gap = 1 / 10;
    for (const k of [-2, -1, 1, 2]) {
      const tt = clip.loop ? clipTime(clip, t + k * gap) : Math.min(Math.max(t + k * gap, 0), clip.duration);
      ch.evaluate(clip, tt, { pose: ghostPose, controls, extra: applyOverrides });
      const outs = ch.deform(ghostPose);
      ctx.strokeStyle = k < 0 ? `rgba(47,127,196,${0.5 - 0.15 * -k})` : `rgba(210,58,48,${0.45 - 0.13 * k})`;
      ctx.lineWidth = 1.2;
      for (const o of outs) ctx.stroke(outlinePath(o, view));
    }
  }

  // ------------------------------------------------------------- pose handles
  let drag = null;
  let hover = null;
  function handles(p) {
    const list = [];
    const near = state.view === 'side' ? ['arm_r', 'leg_r', 'arm_l', 'leg_l'] : ['arm_l', 'arm_r', 'leg_l', 'leg_r'];
    for (const name of near) {
      const c = ch.ik.find((k) => k.name === name);
      const [x, y] = p.tail(c.lowerIndex);
      list.push({ id: name, kind: 'ik', x, y });
    }
    const [hx, hy] = p.head(ch.skeleton.index('hips'));
    list.push({ id: 'hips', kind: 'hips', x: hx, y: hy });
    const [tx, ty] = p.tail(ch.skeleton.index('head'));
    list.push({ id: 'head', kind: 'head', x: tx, y: ty });
    return list;
  }
  function applyOverrides(c) {
    for (const [id, o] of Object.entries(state.overrides)) {
      if (o.kind === 'ik') c.ik(id, o.x, o.y);
      else if (o.kind === 'hips') c.move('hips', o.dx, o.dy);
      else if (o.kind === 'head') c.orient('head', o.angle);
    }
  }
  const toModel = (e) => {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left - view.ox) / view.scale, (view.oy - (e.clientY - r.top)) / view.scale];
  };
  function hit(e) {
    if (!state.overlays.handles) return null;
    const r = canvas.getBoundingClientRect();
    const px = e.clientX - r.left;
    const py = e.clientY - r.top;
    let best = null;
    let bd = e.pointerType === 'touch' ? 26 : 14;
    for (const h of handles(shown)) {
      const d = Math.hypot(view.ox + h.x * view.scale - px, view.oy - h.y * view.scale - py);
      if (d < bd) {
        bd = d;
        best = h;
      }
    }
    return best;
  }
  canvas.addEventListener('pointerdown', (e) => {
    const h = hit(e);
    if (!h) return;
    const m = toModel(e);
    drag = { id: h.id, kind: h.kind, start: m, base: state.overrides[h.id] || { dx: 0, dy: 0 } };
    canvas.setPointerCapture(e.pointerId);
    moveDrag(e);
  });
  function moveDrag(e) {
    const [mx, my] = toModel(e);
    if (drag.kind === 'ik') state.overrides[drag.id] = { kind: 'ik', x: mx, y: my };
    else if (drag.kind === 'hips') state.overrides.hips = { kind: 'hips', dx: drag.base.dx + mx - drag.start[0], dy: drag.base.dy + my - drag.start[1] };
    else {
      const [px, py] = shown.head(ch.skeleton.index('head'));
      state.overrides.head = { kind: 'head', angle: Math.atan2(my - py, mx - px) };
    }
    $('clear-pose').disabled = false;
  }
  canvas.addEventListener('pointermove', (e) => {
    if (drag) return moveDrag(e);
    const h = hit(e);
    hover = h ? h.id : null;
    canvas.style.cursor = h ? 'grab' : 'default';
  });
  const endDrag = () => (drag = null);
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
  $('clear-pose').addEventListener('click', () => {
    state.overrides = {};
    $('clear-pose').disabled = true;
  });

  // --------------------------------------------------------------------- loop
  let last = performance.now();
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (state.playing) state.time += dt * state.speed;
    if (W > 0 && H > 0) draw(now, dt);
    requestAnimationFrame(frame);
  }

  function draw(now, dt) {
    const clip = ch.clip(state.clip);
    const t = clipTime(clip, state.time);
    ch.evaluate(clip, t, { pose, controls, extra: applyOverrides });
    shown = pose;
    if (fade) {
      const w = (now - fade.start) / fade.dur;
      if (w >= 1) fade = null;
      else {
        blendPose.blend(fromPose, pose, w * w * (3 - 2 * w));
        shown = blendPose;
      }
    }
    computeView(dt);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawPaper(clip);
    if (state.overlays.onion && !fade) drawGhosts(clip, t);
    const outlines = ch.deform(shown);
    // contact shadow
    const [hx] = shown.head(ch.skeleton.index('hips'));
    ctx.fillStyle = 'rgba(20, 30, 45, 0.08)';
    ctx.beginPath();
    ctx.ellipse(view.ox + hx * view.scale, view.oy, ch.dims.H * 0.16 * view.scale, ch.dims.H * 0.018 * view.scale, 0, 0, Math.PI * 2);
    ctx.fill();
    drawCharacter(ctx, ch, outlines, { view, ...renderOpts() });
    if (state.overlays.weights || state.overlays.mesh) {
      const full = ch.deform(shown, { all: true });
      if (state.overlays.weights) drawWeights(ctx, ch, full, view, { alpha: 0.78 });
      if (state.overlays.mesh) drawWireframe(ctx, ch, full, view);
    }
    if (state.overlays.skeleton) drawSkeleton(ctx, ch, shown, view, { alpha: 0.9 });
    if (state.overlays.handles) drawHandles(ctx, handles(shown), view, { active: drag?.id, hover });
    const fps = 24;
    const total = Math.max(1, Math.round(clip.duration * fps));
    note.textContent = `${label(clip.name)} · frame ${Math.min(total, Math.floor(t * fps) + 1)} of ${total}`;
    if (!scrubbing) scrub.value = String(Math.round((t / clip.duration) * 1000));
    $('time').textContent = `${t.toFixed(2)} s`;
  }

  // --------------------------------------------------------------- variations
  const varsEl = $('vars');
  let varToken = 0;
  function renderVariations() {
    const token = ++varToken;
    const base = state.seed || 'fin';
    const seeds = Array.from({ length: 6 }, (_, i) => `${base}${String.fromCharCode(97 + i)}`);
    varsEl.innerHTML = seeds
      .map((s) => `<button type="button" data-seed="${s}" aria-pressed="false" title="Seed ${s}"><canvas width="160" height="208"></canvas></button>`)
      .join('');
    let i = 0;
    const next = () => {
      if (token !== varToken || i >= seeds.length) return;
      const btn = varsEl.children[i];
      const v = createCharacter({ view: state.view, preset: state.preset, seed: seeds[i] });
      const outs = v.deform(v.restPose());
      const cv = btn.querySelector('canvas');
      const c2 = cv.getContext('2d');
      const b = Character.bounds(outs);
      const scale = Math.min(140 / (b[2] - b[0]), 188 / b[3]);
      c2.fillStyle = '#fdfdfb';
      c2.fillRect(0, 0, 160, 208);
      drawCharacter(c2, v, outs, { view: { scale, ox: 80 - ((b[0] + b[2]) / 2) * scale, oy: 200 }, style: state.style, colors: state.colors });
      i++;
      setTimeout(next, 0);
    };
    setTimeout(next, 30);
  }
  varsEl.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-seed]');
    if (!b) return;
    state.seed = b.dataset.seed;
    seedInput.value = state.seed;
    setParamsFromPreset();
    build();
    renderVariations();
    remember();
  });

  // ------------------------------------------------------------------- export
  const toast = $('toast');
  let toastTimer = 0;
  function say(msg) {
    toast.textContent = msg;
    toast.classList.add('on');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove('on'), 2600);
  }
  const ALLOWED = new Set('gif png jpg jpeg webp json txt svg zip html csv md'.split(' '));
  const downloadsReady = window.claude?.use ? window.claude.use('downloads').catch(() => null) : Promise.resolve(null);
  const bytesOf = async (data) =>
    data instanceof Blob ? new Uint8Array(await data.arrayBuffer()) : typeof data === 'string' ? new TextEncoder().encode(data) : data;

  async function saveFile(name, data) {
    const cap = await downloadsReady;
    if (cap) {
      let filename = name;
      let payload = data;
      if (!ALLOWED.has(name.split('.').pop())) {
        payload = zipFiles([{ name, data: await bytesOf(data) }]);
        filename = `${name}.zip`;
      }
      try {
        const r = await cap.save({ filename, data: payload });
        if (r?.status === 'saved') say(`Saved ${filename}`);
      } catch (err) {
        if (err?.code !== 'declined') say(`Could not save ${filename}${err?.message ? `: ${err.message}` : ''}`);
      }
      return;
    }
    const blob = data instanceof Blob ? data : new Blob([data]);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    say(`Downloaded ${name}`);
  }

  const canvasBlob = (cv) => (cv.convertToBlob ? cv.convertToBlob({ type: 'image/png' }) : new Promise((r) => cv.toBlob(r, 'image/png')));

  async function framePNG() {
    const outs = ch.deform(shown);
    const [x0, y0, x1, y1] = Character.bounds(outs);
    const scale = 900 / ch.dims.H;
    const pad = 24;
    const w = Math.ceil((x1 - x0) * scale + 2 * pad);
    const h = Math.ceil((y1 - y0) * scale + 2 * pad);
    const cv = document.createElement('canvas');
    cv.width = w;
    cv.height = h;
    drawCharacter(cv.getContext('2d'), ch, outs, { view: { scale, ox: pad - x0 * scale, oy: pad + y1 * scale }, ...renderOpts() });
    return canvasBlob(cv);
  }

  async function spriteSheet() {
    const clips = $('sheet-clips').value === 'current' ? [state.clip] : ch.clipNames.filter((c) => c !== 'rest');
    const { canvas: cv, atlas } = renderSpriteSheet(ch, {
      clips,
      frames: Number($('sheet-frames').value),
      cell: Number($('sheet-cell').value),
      ...renderOpts(),
    });
    atlas.image = 'sheet.png';
    return { png: await canvasBlob(cv), atlas };
  }

  const svgOf = (clip) =>
    clip === 'rest'
      ? svgFrame(ch, { width: 640, height: 640, ground: true, ...renderOpts() })
      : svgAnimation(ch, clip, { width: 640, height: 640, ...renderOpts() });

  const exporters = {
    png: async (base) => saveFile(`${base}-${state.clip}.png`, await framePNG()),
    svg: async (base) => saveFile(`${base}-${state.clip}.svg`, svgOf(state.clip)),
    glb: async (base) => saveFile(`${base}.glb`, exportGLB(ch, renderOpts())),
    json: async (base) => saveFile(`${base}.rig.json`, JSON.stringify(rigJSON(ch))),
    sheet: async (base) => {
      const { png, atlas } = await spriteSheet();
      await saveFile(`${base}-sheet.zip`, zipFiles([{ name: 'sheet.png', data: await bytesOf(png) }, { name: 'sheet.json', data: JSON.stringify(atlas, null, 2) }]));
    },
    all: async (base) => {
      const { png, atlas } = await spriteSheet();
      const files = [
        { name: `${base}.glb`, data: exportGLB(ch, renderOpts()) },
        { name: `${base}.rig.json`, data: JSON.stringify(rigJSON(ch)) },
        { name: 'sheet.png', data: await bytesOf(png) },
        { name: 'sheet.json', data: JSON.stringify(atlas, null, 2) },
        ...ch.clipNames.map((c) => ({ name: `svg/${base}-${c}.svg`, data: svgOf(c) })),
      ];
      await saveFile(`${base}.zip`, zipFiles(files));
    },
  };
  document.querySelectorAll('[data-export]').forEach((b) =>
    b.addEventListener('click', async () => {
      const base = `figure-${state.view}${state.seed ? `-${state.seed}` : ''}`;
      b.disabled = true;
      try {
        await exporters[b.dataset.export](base.replace(/[^\w.-]+/g, '_'));
      } catch (err) {
        say(`Export failed: ${err.message}`);
      } finally {
        b.disabled = false;
      }
    }),
  );

  function renderStats() {
    const verts = ch.parts.reduce((s, p) => s + p.vertices.length / 2, 0);
    const tris = ch.parts.reduce((s, p) => s + p.triangles.length / 3, 0);
    const clip = ch.clip(state.clip);
    const speed = clip.speed ? ` at ${clip.speed.toFixed(2)} m/s` : '';
    $('stats').textContent = `${ch.skeleton.bones.length} bones, ${ch.ik.length} IK chains, ${ch.parts.length} parts, ${verts.toLocaleString()} vertices, ${tris.toLocaleString()} triangles. ${label(clip.name)}: ${clip.duration.toFixed(2)} s ${clip.loop ? 'loop' : 'one-shot'}${speed}.`;
  }

  // ----------------------------------------------------------------- keyboard
  window.addEventListener('keydown', (e) => {
    const tag = e.target.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === ' ' && tag !== 'BUTTON') {
      e.preventDefault();
      state.playing = !state.playing;
      syncPlay();
    } else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      state.playing = false;
      syncPlay();
      state.time += (e.key === 'ArrowRight' ? 1 : -1) / 24;
    } else if (e.key === 'r' || e.key === 'R') randomFigure();
  });

  // --------------------------------------------------------------------- boot
  function start(saved) {
    try {
      restore(saved && Object.keys(saved).length ? saved : JSON.parse(localStorage.getItem(STORE) || 'null'));
    } catch {
      /* ignore bad saved state */
    }
    presetSel.value = state.preset;
    seedInput.value = state.seed;
    speedSel.value = String(state.speed);
    syncView();
    syncSliders();
    syncDisplay();
    syncOverlays();
    syncPlay();
    build();
    renderVariations();
    resize();
    requestAnimationFrame(frame);
  }
  window.claude?.hot?.snapshot?.(() => persisted());
  if (window.claude?.hot?.ready) window.claude.hot.ready(start);
  else start(window.claude?.hot?.data ?? {});
}
