import test from 'node:test';
import assert from 'node:assert/strict';
import { createCharacter, buildGLTF, toGLB, parseGLB, exportGLTF, rigJSON, svgFrame, svgAnimation, svgLineup, bakeClip } from '../src/index.js';
import { zipFiles, crc32 } from '../src/export/zip.js';
import { matMul } from '../src/math.js';

const side = createCharacter({ preset: 'heroic', view: 'side' });
const front = createCharacter({ preset: 'average', view: 'front' });

const COMPONENTS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const ARRAYS = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };

function readAccessor(json, bin, index) {
  const acc = json.accessors[index];
  const view = json.bufferViews[acc.bufferView];
  const Type = ARRAYS[acc.componentType];
  const offset = (view.byteOffset || 0) + (acc.byteOffset || 0);
  const count = acc.count * COMPONENTS[acc.type];
  const copy = bin.slice(offset, offset + count * Type.BYTES_PER_ELEMENT);
  return new Type(copy.buffer, copy.byteOffset, count);
}

/** Sample a LINEAR glTF channel at a keyframe time. */
function channelValue(json, bin, sampler, t) {
  const times = readAccessor(json, bin, sampler.input);
  const values = readAccessor(json, bin, sampler.output);
  const k = times.findIndex((x) => Math.abs(x - t) < 1e-6);
  assert.ok(k >= 0, 'keyframe time');
  const w = values.length / times.length;
  return Array.from(values.slice(k * w, k * w + w));
}

/** Skin every vertex of a glTF built by fin at keyframe `frame` of animation `ai`, like a viewer would. */
function skinGLTF({ json, bin }, ai, t) {
  const nodes = json.nodes.map((n) => ({ t: n.translation || [0, 0, 0], r: n.rotation || [0, 0, 0, 1], s: n.scale || [1, 1, 1] }));
  if (ai >= 0) {
    const anim = json.animations[ai];
    for (const ch of anim.channels) {
      const v = channelValue(json, bin, anim.samplers[ch.sampler], t);
      const n = nodes[ch.target.node];
      if (ch.target.path === 'rotation') n.r = v;
      else if (ch.target.path === 'translation') n.t = v;
      else n.s = v;
    }
  }
  // 2D affine per node (rotation about z only)
  const local = nodes.map(({ t: [x, y], r, s: [sx, sy] }) => {
    const ang = 2 * Math.atan2(r[2], r[3]);
    const c = Math.cos(ang);
    const sn = Math.sin(ang);
    return [c * sx, sn * sx, -sn * sy, c * sy, x, y];
  });
  const world = [];
  const parent = new Map();
  json.nodes.forEach((n, i) => (n.children || []).forEach((c) => parent.set(c, i)));
  const worldOf = (i) => world[i] || (world[i] = parent.has(i) ? matMul(worldOf(parent.get(i)), local[i]) : local[i]);
  const skin = json.skins[0];
  const ibm = readAccessor(json, bin, skin.inverseBindMatrices);
  const jointMats = skin.joints.map((node, j) => {
    const m = ibm.slice(j * 16, j * 16 + 16);
    return matMul(worldOf(node), [m[0], m[1], m[4], m[5], m[12], m[13]]);
  });
  return json.meshes[0].primitives.map((prim) => {
    const pos = readAccessor(json, bin, prim.attributes.POSITION);
    const J = readAccessor(json, bin, prim.attributes.JOINTS_0);
    const W = readAccessor(json, bin, prim.attributes.WEIGHTS_0);
    const n = pos.length / 3;
    const out = new Float64Array(n * 2);
    for (let v = 0; v < n; v++) {
      for (let k = 0; k < 4; k++) {
        const w = W[v * 4 + k];
        if (!w) continue;
        const m = jointMats[J[v * 4 + k]];
        out[2 * v] += w * (m[0] * pos[3 * v] + m[2] * pos[3 * v + 1] + m[4]);
        out[2 * v + 1] += w * (m[1] * pos[3 * v] + m[3] * pos[3 * v + 1] + m[5]);
      }
    }
    return out;
  });
}

for (const ch of [side, front]) {
  test(`glTF animation reproduces the rig (${ch.view})`, () => {
    const gltf = buildGLTF(ch, { outlines: false, fps: 24 });
    const glb = toGLB(gltf);
    assert.equal(glb.length % 4, 0);
    const back = parseGLB(glb);
    assert.deepEqual(back.json, JSON.parse(JSON.stringify(gltf.json)));
    assert.equal(back.json.meshes[0].primitives.length, ch.parts.length);
    const H = ch.dims.H;
    back.json.animations.forEach((anim, ai) => {
      const baked = bakeClip(ch, anim.name, 24);
      for (const f of [0, Math.floor(baked.frames / 3), Math.floor((2 * baked.frames) / 3)]) {
        const t = baked.times[f];
        const ours = ch.deform(ch.evaluate(anim.name, t), { all: true });
        const theirs = skinGLTF(back, ai, Math.fround(t));
        ours.forEach((o, p) => {
          let err = 0;
          for (let k = 0; k < o.length; k++) err = Math.max(err, Math.abs(o[k] - theirs[p][k]));
          assert.ok(err < 1e-4 * H, `${anim.name} f${f} part ${p}: ${err}`);
        });
      }
    });
  });
}

test('glTF with outline rings has a fill and a line primitive per part', () => {
  const { json } = buildGLTF(side, { clips: ['walk'] });
  assert.equal(json.meshes[0].primitives.length, side.parts.length * 2);
  assert.equal(json.animations.length, 1);
  assert.equal(json.skins[0].joints.length, side.skeleton.bones.length);
  for (const prim of json.meshes[0].primitives) {
    const acc = json.accessors[prim.attributes.POSITION];
    assert.ok(acc.min && acc.max);
  }
  const text = exportGLTF(side, { clips: [] });
  const parsed = JSON.parse(text);
  assert.ok(parsed.buffers[0].uri.startsWith('data:application/octet-stream;base64,'));
  assert.equal(parsed.animations, undefined);
});

test('rig JSON carries bones, skinned parts and baked tracks', () => {
  const rig = rigJSON(front, { fps: 12, clips: ['jumping_jacks'] });
  const roundTrip = JSON.parse(JSON.stringify(rig));
  assert.equal(roundTrip.format, 'fin-rig');
  assert.equal(roundTrip.bones.length, front.skeleton.bones.length);
  assert.equal(roundTrip.bones[0].parent, null);
  for (const b of roundTrip.bones.slice(1)) assert.ok(roundTrip.bones.some((p) => p.name === b.parent));
  assert.equal(roundTrip.parts.length, front.parts.length);
  for (const p of roundTrip.parts) {
    const n = p.vertices.length / 2;
    assert.equal(p.joints.length, n * 4);
    assert.equal(p.weights.length, n * 4);
    assert.ok(Math.max(...p.triangles) < n);
  }
  const anim = roundTrip.animations[0];
  assert.equal(anim.name, 'jumping_jacks');
  for (const track of Object.values(anim.tracks)) for (const values of Object.values(track)) assert.equal(values.length, anim.frames);
  // replay one frame with plain FK + LBS from the JSON alone
  const f = 4;
  const world = [];
  roundTrip.bones.forEach((b, i) => {
    const tr = anim.tracks[b.name] || {};
    const r = tr.rotation ? tr.rotation[f] : b.rotation;
    const x = tr.x ? tr.x[f] : b.x;
    const y = tr.y ? tr.y[f] : b.y;
    const sx = tr.scaleX ? tr.scaleX[f] : 1;
    const sy = tr.scaleY ? tr.scaleY[f] : 1;
    const local = [Math.cos(r) * sx, Math.sin(r) * sx, -Math.sin(r) * sy, Math.cos(r) * sy, x, y];
    const parent = roundTrip.bones.findIndex((p) => p.name === b.parent);
    world[i] = parent >= 0 ? matMul(world[parent], local) : local;
  });
  const skin = world.map((w, i) => matMul(w, front.skeleton.bones[i].invBind));
  const t = (f / (anim.frames - 1)) * anim.duration;
  const ours = front.deform(front.evaluate('jumping_jacks', t));
  const part = roundTrip.parts[0];
  for (let v = 0; v < part.outlineCount; v++) {
    let x = 0;
    let y = 0;
    for (let k = 0; k < 4; k++) {
      const w = part.weights[v * 4 + k];
      const m = skin[part.joints[v * 4 + k]];
      x += w * (m[0] * part.vertices[2 * v] + m[2] * part.vertices[2 * v + 1] + m[4]);
      y += w * (m[1] * part.vertices[2 * v] + m[3] * part.vertices[2 * v + 1] + m[5]);
    }
    assert.ok(Math.hypot(x - ours[0][2 * v], y - ours[0][2 * v + 1]) < 1e-3 * front.dims.H);
  }
});

test('SVG exports are well formed', () => {
  const frame = svgFrame(side, { width: 300, height: 400, ground: true });
  assert.match(frame, /^<svg [^>]*viewBox="0 0 300 400"/);
  assert.ok(!frame.includes('NaN'));
  const anim = svgAnimation(side, 'walk', { fps: 12 });
  const frames = Math.round(side.clip('walk').duration * 12) + 1;
  const animate = anim.match(/<animate [^>]*values="([^"]*)"/);
  assert.ok(animate);
  assert.equal(animate[1].split(';').length, frames);
  assert.equal((anim.match(/<animate /g) || []).length, side.parts.length);
  const lineup = svgLineup([side, createCharacter({ preset: 'child', view: 'side' })]);
  assert.ok(lineup.endsWith('</svg>') && !lineup.includes('NaN'));
});

test('zip archive has valid headers and checksums', () => {
  assert.equal(crc32(new TextEncoder().encode('123456789')), 0xcbf43926);
  const files = [
    { name: 'a.txt', data: 'hello' },
    { name: 'dir/b.bin', data: new Uint8Array([1, 2, 3, 250]) },
  ];
  const zip = zipFiles(files, new Date(2026, 0, 2, 3, 4, 6));
  const dv = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
  assert.equal(dv.getUint32(0, true), 0x04034b50);
  const eocd = zip.length - 22;
  assert.equal(dv.getUint32(eocd, true), 0x06054b50);
  assert.equal(dv.getUint16(eocd + 10, true), 2);
  // walk local headers
  let o = 0;
  for (const f of files) {
    const data = typeof f.data === 'string' ? new TextEncoder().encode(f.data) : f.data;
    assert.equal(dv.getUint32(o, true), 0x04034b50);
    assert.equal(dv.getUint32(o + 14, true), crc32(data));
    const size = dv.getUint32(o + 18, true);
    const nameLen = dv.getUint16(o + 26, true);
    const extra = dv.getUint16(o + 28, true);
    assert.equal(new TextDecoder().decode(zip.subarray(o + 30, o + 30 + nameLen)), f.name);
    assert.deepEqual(Array.from(zip.subarray(o + 30 + nameLen + extra, o + 30 + nameLen + extra + size)), Array.from(data));
    o += 30 + nameLen + extra + size;
  }
});
