// glTF 2.0 export: a skinned mesh (one primitive per body part plus an
// outline ring per part), the joint hierarchy, and every clip as a baked
// animation. Loads in Blender, Godot, Unity (glTFast), three.js, Babylon, etc.
//
// The figure lies in the XY plane facing +z; parts are separated by tiny z
// offsets so the draw order survives in 3D engines (view it with an
// orthographic camera looking down -z).

import { bakeClip, animatedChannels } from './bake.js';
import { loopNormals } from '../geometry.js';
import { resolveStyle, defaultLineWidth } from '../style.js';
import { MAX_INFLUENCES } from '../mesh.js';

const FLOAT = 5126;
const USHORT = 5123;
const UINT = 5125;
const ARRAY_BUFFER = 34962;
const ELEMENT_ARRAY_BUFFER = 34963;

class BinWriter {
  constructor() {
    this.parts = [];
    this.length = 0;
    this.bufferViews = [];
    this.accessors = [];
  }

  view(bytes, target) {
    const pad = (4 - (this.length % 4)) % 4;
    if (pad) {
      this.parts.push(new Uint8Array(pad));
      this.length += pad;
    }
    const view = { buffer: 0, byteOffset: this.length, byteLength: bytes.byteLength };
    if (target) view.target = target;
    this.parts.push(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
    this.length += bytes.byteLength;
    this.bufferViews.push(view);
    return this.bufferViews.length - 1;
  }

  accessor(data, type, { target, minmax = false } = {}) {
    const comps = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }[type];
    const componentType = data instanceof Float32Array ? FLOAT : data instanceof Uint16Array ? USHORT : UINT;
    const acc = {
      bufferView: this.view(data, target),
      componentType,
      count: data.length / comps,
      type,
    };
    if (minmax) {
      const min = new Array(comps).fill(Infinity);
      const max = new Array(comps).fill(-Infinity);
      for (let i = 0; i < data.length; i++) {
        const k = i % comps;
        if (data[i] < min[k]) min[k] = data[i];
        if (data[i] > max[k]) max[k] = data[i];
      }
      acc.min = min.map(Math.fround);
      acc.max = max.map(Math.fround);
    }
    this.accessors.push(acc);
    return this.accessors.length - 1;
  }

  bytes() {
    const out = new Uint8Array(this.length);
    let o = 0;
    for (const p of this.parts) {
      out.set(p, o);
      o += p.byteLength;
    }
    return out;
  }
}

function hexToRGBA(hex, alpha = 1) {
  const h = hex.replace('#', '');
  const v = h.length === 3 ? h.split('').map((c) => parseInt(c + c, 16)) : [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
  // glTF colours are linear
  const lin = (c) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return [lin(v[0]), lin(v[1]), lin(v[2]), alpha];
}

const quatZ = (a) => [0, 0, Math.sin(a / 2), Math.cos(a / 2)];

/**
 * Build glTF JSON + binary buffer.
 * options: { fps = 30, outlines = true, lineWidth, style = 'layered', colors, clips, merge = false }
 */
export function buildGLTF(character, options = {}) {
  const { fps = 30, outlines = true } = options;
  const style = resolveStyle(options.style || 'layered', options.colors);
  const lineWidth = options.lineWidth ?? defaultLineWidth(character);
  const bin = new BinWriter();
  const { bones } = character.skeleton;
  const n = bones.length;
  const dz = character.dims.H * 0.002;

  // joints: node i = bone i
  const nodes = bones.map((b) => {
    const node = { name: b.name, translation: [b.x, b.y, 0], rotation: quatZ(b.rotation) };
    return node;
  });
  bones.forEach((b, i) => {
    if (b.parent >= 0) (nodes[b.parent].children ||= []).push(i);
  });

  const ibm = new Float32Array(n * 16);
  bones.forEach((b, i) => {
    const [a, bb, c, d, e, f] = b.invBind;
    ibm.set([a, bb, 0, 0, c, d, 0, 0, 0, 0, 1, 0, e, f, 0, 1], i * 16);
  });
  const ibmAcc = bin.accessor(ibm, 'MAT4');

  const materials = [
    { name: 'fill', color: style.fill },
    { name: 'far', color: style.far },
    { name: 'line', color: style.stroke || '#000000' },
  ].map((m) => ({
    name: m.name,
    pbrMetallicRoughness: { baseColorFactor: hexToRGBA(m.color), metallicFactor: 0, roughnessFactor: 1 },
    doubleSided: true,
    extensions: { KHR_materials_unlit: {} },
  }));

  const groups = options.merge ? [character.parts.map((_, i) => i)] : character.groups;
  const groupOf = new Map();
  groups.forEach((g, gi) => g.forEach((p, k) => groupOf.set(p, [gi, k])));

  const primitives = [];
  const addPrimitive = (xy, zOf, joints, weights, indices, material) => {
    const count = xy.length / 2;
    const pos = new Float32Array(count * 3);
    for (let v = 0; v < count; v++) {
      pos[3 * v] = xy[2 * v];
      pos[3 * v + 1] = xy[2 * v + 1];
      pos[3 * v + 2] = zOf;
    }
    const big = count > 65535;
    primitives.push({
      attributes: {
        POSITION: bin.accessor(pos, 'VEC3', { target: ARRAY_BUFFER, minmax: true }),
        JOINTS_0: bin.accessor(Uint16Array.from(joints), 'VEC4', { target: ARRAY_BUFFER }),
        WEIGHTS_0: bin.accessor(Float32Array.from(weights), 'VEC4', { target: ARRAY_BUFFER }),
      },
      indices: bin.accessor(big ? Uint32Array.from(indices) : Uint16Array.from(indices), 'SCALAR', { target: ELEMENT_ARRAY_BUFFER }),
      material,
    });
  };

  character.parts.forEach((part, pi) => {
    const [gi, k] = groupOf.get(pi);
    const zLine = 2 * gi * dz;
    const zFill = (2 * gi + 1) * dz + k * dz * 0.1;
    addPrimitive(part.vertices, zFill, part.joints, part.weights, part.triangles, part.shade ? 1 : 0);
    if (outlines && style.stroke) {
      const N = part.outlineCount;
      const ring = part.vertices.slice(0, N * 2);
      const normals = loopNormals(Array.from(ring));
      const xy = new Float64Array(N * 4);
      const J = new Uint16Array(N * 2 * MAX_INFLUENCES);
      const W = new Float32Array(N * 2 * MAX_INFLUENCES);
      for (let i = 0; i < N; i++) {
        xy[2 * i] = ring[2 * i];
        xy[2 * i + 1] = ring[2 * i + 1];
        xy[2 * (N + i)] = ring[2 * i] + normals[2 * i] * lineWidth;
        xy[2 * (N + i) + 1] = ring[2 * i + 1] + normals[2 * i + 1] * lineWidth;
        for (let m = 0; m < MAX_INFLUENCES; m++) {
          J[i * MAX_INFLUENCES + m] = J[(N + i) * MAX_INFLUENCES + m] = part.joints[i * MAX_INFLUENCES + m];
          W[i * MAX_INFLUENCES + m] = W[(N + i) * MAX_INFLUENCES + m] = part.weights[i * MAX_INFLUENCES + m];
        }
      }
      const idx = [];
      for (let i = 0; i < N; i++) {
        const j = (i + 1) % N;
        idx.push(i, j, N + j, i, N + j, N + i);
      }
      addPrimitive(xy, zLine, J, W, idx, 2);
    }
  });

  const meshNode = nodes.length;
  nodes.push({ name: 'figure', mesh: 0, skin: 0 });

  const animations = [];
  for (const name of options.clips || character.clipNames) {
    const baked = bakeClip(character, name, fps);
    const channels = animatedChannels(character, baked);
    const input = bin.accessor(Float32Array.from(baked.times), 'SCALAR', { minmax: true });
    const samplers = [];
    const chans = [];
    const F = baked.frames + 1;
    const L = baked.local;
    bones.forEach((b, i) => {
      const ch = channels[i];
      const add = (path, data, type) => {
        samplers.push({ input, output: bin.accessor(data, type), interpolation: 'LINEAR' });
        chans.push({ sampler: samplers.length - 1, target: { node: i, path } });
      };
      if (ch.rotation) {
        const q = new Float32Array(F * 4);
        let prev = null;
        for (let f = 0; f < F; f++) {
          let r = quatZ(L[(f * n + i) * 5]);
          if (prev && prev[2] * r[2] + prev[3] * r[3] < 0) r = r.map((v) => -v);
          q.set(r, f * 4);
          prev = r;
        }
        add('rotation', q, 'VEC4');
      }
      if (ch.translation) {
        const t = new Float32Array(F * 3);
        for (let f = 0; f < F; f++) t.set([L[(f * n + i) * 5 + 1], L[(f * n + i) * 5 + 2], 0], f * 3);
        add('translation', t, 'VEC3');
      }
      if (ch.scale) {
        const s = new Float32Array(F * 3);
        for (let f = 0; f < F; f++) s.set([L[(f * n + i) * 5 + 3], L[(f * n + i) * 5 + 4], 1], f * 3);
        add('scale', s, 'VEC3');
      }
    });
    if (chans.length) animations.push({ name, samplers, channels: chans, extras: { loop: baked.loop, speed: baked.speed } });
  }

  const json = {
    asset: { version: '2.0', generator: 'fin humanoid rigger' },
    extensionsUsed: ['KHR_materials_unlit'],
    scene: 0,
    scenes: [{ name: 'figure', nodes: [0, meshNode] }],
    nodes,
    meshes: [{ name: 'figure', primitives }],
    skins: [{ name: 'rig', inverseBindMatrices: ibmAcc, joints: bones.map((_, i) => i), skeleton: 0 }],
    materials,
    animations,
    accessors: bin.accessors,
    bufferViews: bin.bufferViews,
    buffers: [{ byteLength: bin.length }],
    extras: {
      view: character.view,
      preset: character.preset,
      ik: character.ik.map((c) => ({ name: c.name, upper: c.upper, lower: c.lower, bend: c.bend })),
    },
  };
  if (!animations.length) delete json.animations;
  return { json, bin: bin.bytes() };
}

/** Pack into a binary .glb file. */
export function toGLB({ json, bin }) {
  const enc = new TextEncoder();
  let jsonBytes = enc.encode(JSON.stringify(json));
  const jsonPad = (4 - (jsonBytes.length % 4)) % 4;
  const binPad = (4 - (bin.length % 4)) % 4;
  const jsonLen = jsonBytes.length + jsonPad;
  const binLen = bin.length + binPad;
  const total = 12 + 8 + jsonLen + 8 + binLen;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); // 'glTF'
  dv.setUint32(4, 2, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, jsonLen, true);
  dv.setUint32(16, 0x4e4f534a, true); // 'JSON'
  out.set(jsonBytes, 20);
  out.fill(0x20, 20 + jsonBytes.length, 20 + jsonLen);
  const b = 20 + jsonLen;
  dv.setUint32(b, binLen, true);
  dv.setUint32(b + 4, 0x004e4942, true); // 'BIN\0'
  out.set(bin, b + 8);
  return out;
}

function base64(bytes) {
  if (typeof Buffer !== 'undefined') return Buffer.from(bytes).toString('base64');
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

/** Self-contained .gltf JSON (buffer embedded as a data URI). */
export function toGLTFJSON({ json, bin }) {
  const copy = { ...json, buffers: [{ byteLength: bin.length, uri: `data:application/octet-stream;base64,${base64(bin)}` }] };
  return JSON.stringify(copy);
}

/** Parse a .glb back into { json, bin } (used by tests and tooling). */
export function parseGLB(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error('not a glb');
  const jsonLen = dv.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLen)));
  const b = 20 + jsonLen;
  const binLen = dv.getUint32(b, true);
  return { json, bin: bytes.subarray(b + 8, b + 8 + binLen) };
}
