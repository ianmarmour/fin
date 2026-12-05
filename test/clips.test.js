import test from 'node:test';
import assert from 'node:assert/strict';
import { createCharacter, Character, PRESET_NAMES } from '../src/index.js';

const SAMPLES = 60;

for (const view of ['side', 'front']) {
  for (const preset of PRESET_NAMES) {
    test(`${view} clips stay sane for ${preset}`, () => {
      const ch = createCharacter({ preset, view });
      const H = ch.dims.H;
      for (const name of ch.clipNames) {
        const clip = ch.clip(name);
        assert.ok(clip.duration > 0, name);
        let minY = Infinity;
        for (let i = 0; i <= SAMPLES; i++) {
          const t = (clip.duration * i) / SAMPLES;
          const pose = ch.evaluate(name, t);
          const outs = ch.deform(pose);
          for (const o of outs)
            for (let k = 0; k < o.length; k++) {
              assert.ok(Number.isFinite(o[k]), `${name} t=${t}`);
              if (k % 2) minY = Math.min(minY, o[k]);
            }
          // nothing flies apart: the figure stays within a few heights of the origin
          const [x0, , x1, y1] = Character.bounds(outs);
          assert.ok(x1 - x0 < 1.6 * H && y1 < 1.6 * H, `${name} bounds t=${t}`);
        }
        // feet barely touch below the ground line (LBS at the toe crease)
        assert.ok(minY > -0.005 * H, `${name} sinks to ${(minY / H) * 100}% H`);
        if (clip.loop) {
          const a = ch.deform(ch.evaluate(name, 0));
          const b = ch.deform(ch.evaluate(name, clip.duration - 1e-6));
          let gap = 0;
          for (let p = 0; p < a.length; p++) for (let k = 0; k < a[p].length; k++) gap = Math.max(gap, Math.abs(a[p][k] - b[p][k]));
          assert.ok(gap < 0.001 * H, `${name} loop seam ${gap}`);
        }
      }
    });
  }
}

test('stance feet stay planted while the body travels', () => {
  for (const preset of ['average', 'heavy', 'child', 'lanky']) {
    const ch = createCharacter({ preset, view: 'side' });
    for (const name of ['walk', 'run']) {
      const clip = ch.clip(name);
      assert.ok(clip.speed > 0);
      const toe = ch.skeleton.index('toe_r');
      const ballY = ch.feet.r.ball[1];
      // find the frames where the right ball is on the ground and check it moves with the ground (-speed)
      let planted = 0;
      const dt = 1e-3;
      for (let i = 0; i < 100; i++) {
        const t = (clip.duration * i) / 100;
        const p0 = ch.evaluate(name, t).head(toe);
        if (Math.abs(p0[1] - ballY) > 1e-6 * ch.dims.H) continue;
        const p1 = ch.evaluate(name, t + dt).head(toe);
        if (Math.abs(p1[1] - ballY) > 1e-6 * ch.dims.H) continue;
        planted++;
        const vx = (p1[0] - p0[0]) / dt;
        assert.ok(Math.abs(vx + clip.speed) < 0.01 * clip.speed, `${preset} ${name} slide at t=${t}: ${vx} vs ${-clip.speed}`);
      }
      assert.ok(planted >= (name === 'walk' ? 30 : 15), `${preset} ${name} planted frames ${planted}`);
    }
  }
});

test('one-shot clips clamp, loops wrap', () => {
  const ch = createCharacter({ view: 'side' });
  const jump = ch.clip('jump');
  const walk = ch.clip('walk');
  assert.equal(ch.clipTime(jump, jump.duration + 5), jump.duration);
  assert.equal(ch.clipTime(jump, -1), 0);
  assert.ok(Math.abs(ch.clipTime(walk, walk.duration * 2.25) - walk.duration * 0.25) < 1e-12);
  assert.throws(() => ch.clip('moonwalk'), /unknown clip/);
});
