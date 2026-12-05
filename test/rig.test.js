import test from 'node:test';
import assert from 'node:assert/strict';
import { createCharacter, PRESET_NAMES, Skeleton, Pose, Controls, solveTwoBone, solvePose, randomParams, PARAM_DEFS } from '../src/index.js';
import { MAX_INFLUENCES } from '../src/mesh.js';
import { signedArea } from '../src/geometry.js';

const cache = new Map();
const character = (preset, view, seed) => {
  const key = `${preset}|${view}|${seed}`;
  if (!cache.has(key)) cache.set(key, createCharacter({ preset, view, seed }));
  return cache.get(key);
};

test('two-bone IK reaches reachable targets and bends the requested way', () => {
  const sk = new Skeleton([
    { name: 'root', parent: null, head: [0, 0], tail: [0, 0.1] },
    { name: 'upper', parent: 'root', head: [0, 0.1], tail: [1, 0.1] },
    { name: 'lower', parent: 'upper', head: [1, 0.1], tail: [2, 0.1] },
  ]);
  for (const [tx, ty] of [[1.2, 0.9], [0.3, -1.2], [-1.5, 0.5]]) {
    for (const bend of [1, -1]) {
      const pose = new Pose(sk);
      const reached = solveTwoBone(pose, 1, 2, tx, ty, bend);
      assert.ok(reached);
      const [ex, ey] = pose.tail(2);
      assert.ok(Math.hypot(ex - tx, ey - ty) < 1e-9, `effector at ${ex},${ey}`);
      // the knee sits on the `bend` side of the hip->target line
      const [ax, ay] = pose.head(1);
      const [kx, ky] = pose.head(2);
      const side = (tx - ax) * (ky - ay) - (ty - ay) * (kx - ax);
      assert.equal(Math.sign(side), bend);
    }
  }
  // out of reach: the chain straightens toward the target
  const pose = new Pose(sk);
  assert.equal(solveTwoBone(pose, 1, 2, 10, 0.1, 1), false);
  const [ex, ey] = pose.tail(2);
  assert.ok(Math.abs(ex - 2) < 1e-3 && Math.abs(ey - 0.1) < 1e-3);
});

test('rest pose skins to the rest mesh', () => {
  const ch = character('average', 'side');
  const out = ch.deform(ch.restPose(), { all: true });
  ch.parts.forEach((p, i) => {
    for (let k = 0; k < p.vertices.length; k++) assert.ok(Math.abs(out[i][k] - p.vertices[k]) < 1e-6); // float32 weights
  });
});

for (const view of ['side', 'front']) {
  test(`every preset builds a sound rig (${view})`, () => {
    for (const preset of PRESET_NAMES) {
      const ch = character(preset, view);
      assert.equal(ch.skeleton.bones.length, 22, preset);
      assert.equal(ch.parts.length, 6, preset);
      assert.ok(ch.clipNames.includes('rest') && ch.clipNames.includes('idle'));
      const H = ch.dims.H;
      for (const part of ch.parts) {
        const ring = Array.from(part.vertices.slice(0, part.outlineCount * 2));
        assert.ok(signedArea(ring) > 0, `${preset} ${part.name} outline is CCW`);
        // triangles are non-degenerate and fill the outline exactly
        const V = part.vertices;
        const T = part.triangles;
        let area = 0;
        for (let t = 0; t < T.length; t += 3) {
          const [a, b, c] = [T[t], T[t + 1], T[t + 2]];
          const ar = ((V[2 * b] - V[2 * a]) * (V[2 * c + 1] - V[2 * a + 1]) - (V[2 * c] - V[2 * a]) * (V[2 * b + 1] - V[2 * a + 1])) / 2;
          assert.ok(ar > 0, `${preset} ${part.name} triangle ${t / 3}`);
          area += ar;
        }
        assert.ok(Math.abs(area - signedArea(ring)) < 1e-9 * H * H, `${preset} ${part.name} fill`);
        // weights: normalised, sorted, only bones of the part
        for (let v = 0; v < V.length / 2; v++) {
          let sum = 0;
          for (let k = 0; k < MAX_INFLUENCES; k++) {
            const w = part.weights[v * MAX_INFLUENCES + k];
            sum += w;
            if (w > 0) assert.ok(part.bones.includes(part.joints[v * MAX_INFLUENCES + k]));
          }
          assert.ok(Math.abs(sum - 1) < 1e-5, `${preset} ${part.name} v${v} weight sum ${sum}`);
        }
      }
      // figure stands on the ground with its head near H
      const [, y0, , y1] = ch.constructor.bounds(ch.deform(ch.restPose()));
      assert.ok(Math.abs(y0) < 1e-3 * H, `${preset} feet at ${y0}`);
      assert.ok(Math.abs(y1 - H) < 0.03 * H, `${preset} top at ${y1} vs ${H}`);
    }
  });
}

test('seeded figures are deterministic and varied', () => {
  const a = createCharacter({ seed: 'fin', view: 'side' });
  const b = createCharacter({ seed: 'fin', view: 'side' });
  const c = createCharacter({ seed: 'fin2', view: 'side' });
  assert.deepEqual(a.params, b.params);
  assert.deepEqual(Array.from(a.parts[0].vertices), Array.from(b.parts[0].vertices));
  assert.notDeepEqual(a.params, c.params);
  for (let s = 0; s < 30; s++) {
    const { preset, params: p } = randomParams(s);
    assert.ok(PRESET_NAMES.includes(preset));
    for (const d of PARAM_DEFS) assert.ok(p[d.key] >= d.min && p[d.key] <= d.max, `${d.key}=${p[d.key]}`);
  }
});

test('random figures build in both views', () => {
  for (let s = 1; s <= 12; s++) {
    for (const view of ['side', 'front']) {
      const ch = character(undefined, view, s);
      const pose = ch.evaluate(ch.clipNames[2], 0.37);
      for (const o of ch.deform(pose)) for (const v of o) assert.ok(Number.isFinite(v));
    }
  }
});

test('IK pins a hand where the editor drags it', () => {
  const ch = character('average', 'side');
  const target = [0.35, 1.45];
  const pose = ch.evaluate('walk', 0.3, { extra: (c) => c.ik('arm_r', ...target) });
  const chain = ch.ik.find((c) => c.name === 'arm_r');
  const [x, y] = pose.tail(chain.lowerIndex);
  assert.ok(Math.hypot(x - target[0], y - target[1]) < 1e-6);
  // solving the same controls twice gives the same pose
  const ctl = new Controls(ch);
  ch.clip('walk').sample(0.3, ctl);
  const p1 = solvePose(ch, ctl);
  const p2 = solvePose(ch, ctl);
  assert.deepEqual(Array.from(p1.local), Array.from(p2.local));
});
