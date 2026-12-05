// Canvas 2D rendering of characters plus rig debug overlays.
// A "view" maps model space (metres, y up) to pixels: px = ox + x*scale, py = oy - y*scale.

import { resolveStyle, drawGroups, defaultLineWidth } from './style.js';
import { MAX_INFLUENCES } from './mesh.js';

export function outlinePath(outline, view) {
  const { scale, ox, oy } = view;
  const p = new Path2D();
  for (let i = 0; i < outline.length; i += 2) {
    const x = ox + outline[i] * scale;
    const y = oy - outline[i + 1] * scale;
    if (i === 0) p.moveTo(x, y);
    else p.lineTo(x, y);
  }
  p.closePath();
  return p;
}

/** Draw the character's outlines with a style ('outline', 'layered', 'ink', 'silhouette' or an object). */
export function drawCharacter(ctx, character, outlines, { view, style = 'layered', colors = {}, lineWidth } = {}) {
  const st = resolveStyle(style, colors);
  const lw = (lineWidth ?? defaultLineWidth(character)) * view.scale;
  const paths = outlines.map((o) => outlinePath(o, view));
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  for (const group of drawGroups(character, st)) {
    if (st.stroke && lw > 0) {
      ctx.strokeStyle = st.stroke;
      ctx.fillStyle = st.stroke;
      ctx.lineWidth = lw * 2;
      for (const i of group) {
        ctx.stroke(paths[i]);
        ctx.fill(paths[i]);
      }
    }
    for (const i of group) {
      ctx.fillStyle = character.parts[i].shade ? st.far : st.fill;
      ctx.fill(paths[i]);
    }
  }
  ctx.restore();
}

/** Distinct, stable colour per bone index. */
export function boneColor(i, alpha = 1) {
  const h = (i * 137.508 + 200) % 360;
  return `hsla(${h.toFixed(1)}, 72%, 52%, ${alpha})`;
}

function boneRGB(i) {
  const h = ((i * 137.508 + 200) % 360) / 360;
  const s = 0.72;
  const l = 0.52;
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  const f = (t) => {
    t = (t + 1) % 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  };
  return [f(h + 1 / 3) * 255, f(h) * 255, f(h - 1 / 3) * 255];
}

/** Skeleton overlay: tapered bones with joint dots. */
export function drawSkeleton(ctx, character, pose, view, { highlight = -1, alpha = 0.95 } = {}) {
  const { bones } = character.skeleton;
  const toPx = ([x, y]) => [view.ox + x * view.scale, view.oy - y * view.scale];
  ctx.save();
  ctx.lineJoin = 'round';
  for (let i = 0; i < bones.length; i++) {
    const [hx, hy] = toPx(pose.head(i));
    const [tx, ty] = toPx(pose.tail(i));
    const len = Math.hypot(tx - hx, ty - hy);
    if (len < 1) continue;
    const ux = (tx - hx) / len;
    const uy = (ty - hy) / len;
    const w = Math.min(len * 0.12, view.scale * 0.025);
    const mx = hx + ux * len * 0.2;
    const my = hy + uy * len * 0.2;
    ctx.beginPath();
    ctx.moveTo(hx, hy);
    ctx.lineTo(mx - uy * w, my + ux * w);
    ctx.lineTo(tx, ty);
    ctx.lineTo(mx + uy * w, my - ux * w);
    ctx.closePath();
    ctx.fillStyle = boneColor(i, i === highlight ? 0.95 : 0.55 * alpha);
    ctx.strokeStyle = boneColor(i, alpha);
    ctx.lineWidth = i === highlight ? 2 : 1;
    ctx.fill();
    ctx.stroke();
  }
  for (let i = 0; i < bones.length; i++) {
    const [hx, hy] = toPx(pose.head(i));
    ctx.beginPath();
    ctx.arc(hx, hy, Math.max(2, view.scale * 0.007), 0, Math.PI * 2);
    ctx.fillStyle = '#fff';
    ctx.strokeStyle = boneColor(i, alpha);
    ctx.lineWidth = 1.5;
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}

/** Triangle wireframe of deformed meshes (pass outlines deformed with { all: true }). */
export function drawWireframe(ctx, character, deformed, view, { color = 'rgba(40, 110, 220, 0.55)' } = {}) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 0.75;
  ctx.beginPath();
  character.parts.forEach((part, k) => {
    const P = deformed[k];
    const T = part.triangles;
    for (let t = 0; t < T.length; t += 3) {
      for (let e = 0; e < 3; e++) {
        const a = T[t + e];
        const b = T[t + ((e + 1) % 3)];
        if (a > b) continue; // each interior edge once (boundary edges may be skipped in one direction)
        ctx.moveTo(view.ox + P[2 * a] * view.scale, view.oy - P[2 * a + 1] * view.scale);
        ctx.lineTo(view.ox + P[2 * b] * view.scale, view.oy - P[2 * b + 1] * view.scale);
      }
    }
    // outline ring
    for (let i = 0; i < part.outlineCount; i++) {
      const j = (i + 1) % part.outlineCount;
      ctx.moveTo(view.ox + P[2 * i] * view.scale, view.oy - P[2 * i + 1] * view.scale);
      ctx.lineTo(view.ox + P[2 * j] * view.scale, view.oy - P[2 * j + 1] * view.scale);
    }
  });
  ctx.stroke();
  ctx.restore();
}

/** Skin weight heat map: each triangle tinted by the bones influencing its vertices. */
export function drawWeights(ctx, character, deformed, view, { alpha = 0.85, bone = -1 } = {}) {
  ctx.save();
  character.parts.forEach((part, k) => {
    if (!part._vertexRGB) {
      const n = part.vertices.length / 2;
      const rgb = new Float32Array(n * 3);
      for (let v = 0; v < n; v++) {
        for (let m = 0; m < MAX_INFLUENCES; m++) {
          const w = part.weights[v * MAX_INFLUENCES + m];
          if (!w) continue;
          const c = boneRGB(part.joints[v * MAX_INFLUENCES + m]);
          rgb[3 * v] += c[0] * w;
          rgb[3 * v + 1] += c[1] * w;
          rgb[3 * v + 2] += c[2] * w;
        }
      }
      part._vertexRGB = rgb;
    }
    const P = deformed[k];
    const T = part.triangles;
    const C = part._vertexRGB;
    for (let t = 0; t < T.length; t += 3) {
      let r = 0;
      let g = 0;
      let b = 0;
      let wsel = 0;
      for (let e = 0; e < 3; e++) {
        const v = T[t + e];
        r += C[3 * v] / 3;
        g += C[3 * v + 1] / 3;
        b += C[3 * v + 2] / 3;
        if (bone >= 0) {
          for (let m = 0; m < MAX_INFLUENCES; m++) {
            if (part.joints[v * MAX_INFLUENCES + m] === bone) wsel += part.weights[v * MAX_INFLUENCES + m] / 3;
          }
        }
      }
      if (bone >= 0) {
        // single-bone view: dark blue (0) -> red (1)
        r = 30 + 225 * wsel;
        g = 40 + 60 * Math.sin(Math.PI * wsel);
        b = 140 * (1 - wsel) + 30;
      }
      ctx.fillStyle = `rgba(${r | 0}, ${g | 0}, ${b | 0}, ${alpha})`;
      ctx.strokeStyle = ctx.fillStyle;
      ctx.lineWidth = 0.6;
      ctx.beginPath();
      for (let e = 0; e < 3; e++) {
        const v = T[t + e];
        const x = view.ox + P[2 * v] * view.scale;
        const y = view.oy - P[2 * v + 1] * view.scale;
        if (e === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
  });
  ctx.restore();
}

/** Draw IK target handles (model-space points). */
export function drawHandles(ctx, handles, view, { active = null, hover = null } = {}) {
  ctx.save();
  for (const h of handles) {
    const x = view.ox + h.x * view.scale;
    const y = view.oy - h.y * view.scale;
    const r = h.id === active ? 9 : h.id === hover ? 8 : 6.5;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = h.id === active ? 'rgba(255, 120, 40, 0.9)' : 'rgba(255, 140, 60, 0.35)';
    ctx.strokeStyle = 'rgba(230, 90, 20, 0.95)';
    ctx.lineWidth = 2;
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x - r - 4, y);
    ctx.lineTo(x + r + 4, y);
    ctx.moveTo(x, y - r - 4);
    ctx.lineTo(x, y + r + 4);
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  ctx.restore();
}
