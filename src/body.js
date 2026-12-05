// Humanoid body builder: turns parameters into a skeleton (world-space rest
// joints), smooth-unioned shape primitives per body part (each primitive is
// bound to a bone), draw layers and IK chain definitions.
//
// Model space: metres, y up, origin on the ground between the feet.
// Side view faces +x (the right side is nearest the camera).
// Front view faces the camera (the character's right is on screen-left, -x).

import { DEG, lerp, smoothstep, clamp } from './math.js';

const SIDES = { l: 1, r: -1 };

/** Proportions shared by both views. */
export function computeDims(p) {
  const H = p.height;
  const headH = H / p.headsTall;
  const B = H - headH; // everything below the chin
  const adult = smoothstep(2.5, 7.5, p.headsTall); // 0 = chibi, 1 = adult
  const rMul = lerp(1.35, 1, adult); // small-proportioned figures get chunkier limbs
  const tMul = lerp(1.3, 1, adult); // ...and chunkier torsos
  const g = p.build;

  const legFrac = clamp(lerp(0.47, 0.575, adult) * p.legs, 0.3, 0.66);
  const hipY = B * legFrac;
  const chinY = B;
  const neckLen = B * 0.055 * p.neck * lerp(0.55, 1, adult);
  const neckBaseY = chinY - neckLen;
  const shoulderY = neckBaseY - B * 0.032;
  const pelvisY = hipY + B * 0.035;
  const waistY = hipY + (shoulderY - hipY) * 0.42;
  const chestBaseY = hipY + (shoulderY - hipY) * 0.62;

  const ankleH = B * 0.048 * Math.pow(p.feet, 0.3);
  const legLen = hipY - ankleH;
  const thigh = legLen * 0.53;
  const shin = legLen * 0.47;
  const kneeY = ankleH + shin;

  const armMul = p.arms * lerp(0.86, 1, adult);
  const upperArm = B * 0.195 * armMul;
  const forearm = B * 0.168 * armMul;
  const hand = B * 0.118 * Math.pow(p.hands, 0.7) * lerp(0.9, 1, adult);

  const headW = headH * p.headWidth;
  const headD = headH * 0.86 * Math.sqrt(p.headWidth / 0.82);

  const footLen = B * 0.165 * p.feet;
  const footW = B * 0.034 * p.feet * rMul;

  return {
    H,
    B,
    headH,
    headW,
    headD,
    adult,
    hipY,
    chinY,
    neckLen,
    neckBaseY,
    shoulderY,
    pelvisY,
    waistY,
    chestBaseY,
    ankleH,
    legLen,
    thigh,
    shin,
    kneeY,
    upperArm,
    forearm,
    hand,
    footLen,
    footW,
    // widths (front half-widths) and depths (side half-depths)
    shoulderHalf: B * 0.118 * p.shoulders,
    chestHalf: B * tMul * 0.1 * p.chest * Math.pow(g, 0.6),
    waistHalf: B * tMul * 0.083 * p.waist * Math.pow(g, 0.8),
    hipHalf: B * tMul * 0.105 * p.hips * Math.pow(g, 0.6),
    chestDepth: B * tMul * 0.072 * p.chest * Math.pow(g, 0.7),
    bellyDepth: B * tMul * 0.064 * p.waist * Math.pow(g, 0.9),
    pelvisDepth: B * tMul * 0.07 * p.hips * Math.pow(g, 0.7),
    neckR: Math.min(headW * 0.3, B * 0.04) * Math.pow(g, 0.4),
    // limb radii
    rDeltoid: B * 0.033 * Math.pow(p.muscle, 0.7) * Math.pow(g, 0.5) * rMul,
    rElbow: B * 0.023 * Math.pow(g, 0.6) * rMul,
    rForearm: B * 0.027 * Math.pow(p.muscle, 0.6) * Math.pow(g, 0.5) * rMul,
    rWrist: B * 0.017 * Math.pow(g, 0.4) * rMul,
    handW: B * 0.027 * p.hands * rMul,
    rThigh: B * 0.06 * Math.pow(g, 0.8) * Math.pow(p.hips, 0.3) * rMul,
    rKnee: B * 0.034 * Math.pow(g, 0.5) * rMul,
    rCalf: B * 0.038 * Math.pow(p.muscle, 0.6) * Math.pow(g, 0.7) * rMul,
    rAnkle: B * 0.021 * Math.pow(g, 0.4) * rMul,
    rHeel: ankleH * 0.48,
    rBall: ankleH * 0.36,
    rToe: ankleH * 0.26,
    blend: B * 0.028 * p.smooth,
  };
}

const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
const along = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];
const polar = (len, angle) => [len * Math.cos(angle), len * Math.sin(angle)];

const cone = (bone, a, b, ra, rb, extra = {}) => ({ type: 'cone', bone, a, b, ra, rb, ...extra });
const ellipse = (bone, c, rx, ry, rot = 0, extra = {}) => ({ type: 'ellipse', bone, c, rx, ry, rot, ...extra });
const circle = (bone, c, r, extra = {}) => ({ type: 'circle', bone, c, r, ...extra });

/** Spine/head bones shared by both views. */
function spineBones(j) {
  return [
    { name: 'root', parent: null, head: [0, 0], rotation: 0, length: j.rootLen },
    { name: 'hips', parent: 'root', head: j.pelvis, tail: j.waist },
    { name: 'spine', parent: 'hips', head: j.waist, tail: j.chestBase },
    { name: 'chest', parent: 'spine', head: j.chestBase, tail: j.neckBase },
    { name: 'neck', parent: 'chest', head: j.neckBase, tail: j.headPivot },
    { name: 'head', parent: 'neck', head: j.headPivot, tail: j.crown },
  ];
}

function limbBones(side, j) {
  return [
    { name: `shoulder_${side}`, parent: 'chest', head: j.clav, tail: j.shoulder },
    { name: `upper_arm_${side}`, parent: `shoulder_${side}`, head: j.shoulder, tail: j.elbow },
    { name: `forearm_${side}`, parent: `upper_arm_${side}`, head: j.elbow, tail: j.wrist },
    { name: `hand_${side}`, parent: `forearm_${side}`, head: j.wrist, tail: j.handTip },
  ];
}

function legBones(side, j) {
  return [
    { name: `thigh_${side}`, parent: 'hips', head: j.hip, tail: j.knee },
    { name: `shin_${side}`, parent: `thigh_${side}`, head: j.knee, tail: j.ankle },
    { name: `foot_${side}`, parent: `shin_${side}`, head: j.ankle, tail: j.ball },
    { name: `toe_${side}`, parent: `foot_${side}`, head: j.ball, tail: j.toeTip },
  ];
}

// ---------------------------------------------------------------- side view

function buildSide(d) {
  const { B, H, headH } = d;
  const j = {
    rootLen: B * 0.12,
    pelvis: [-B * 0.005, d.pelvisY],
    waist: [B * 0.008, d.waistY],
    chestBase: [0, d.chestBaseY],
    neckBase: [-B * 0.012, d.neckBaseY],
    headPivot: [B * 0.004, d.chinY + headH * 0.22],
    crown: [-headH * 0.02, H],
  };
  const bones = spineBones(j);
  const limbs = {};
  for (const side of ['l', 'r']) {
    const shoulder = [-B * 0.006, d.shoulderY];
    const elbow = add(shoulder, polar(d.upperArm, -86 * DEG));
    const wrist = add(elbow, polar(d.forearm, -79 * DEG));
    const handTip = add(wrist, polar(d.hand, -82 * DEG));
    const hip = [0, d.hipY];
    const knee = [B * 0.012, d.kneeY];
    const ankle = [0, d.ankleH];
    const heel = [-d.footLen * 0.26 + d.rHeel, d.rHeel];
    const ball = [d.footLen * 0.5, d.rBall];
    const toeTip = [d.footLen * 0.74 - d.rToe, d.rToe];
    limbs[side] = { clav: [B * 0.02, d.neckBaseY - B * 0.012], shoulder, elbow, wrist, handTip, hip, knee, ankle, heel, ball, toeTip };
  }
  for (const side of ['l', 'r']) bones.push(...limbBones(side, limbs[side]));
  for (const side of ['l', 'r']) bones.push(...legBones(side, limbs[side]));

  const torso = [
    ellipse('hips', [-B * 0.01, d.pelvisY - B * 0.005], d.pelvisDepth, B * 0.068),
    circle('hips', [-d.pelvisDepth * 0.45, d.hipY - B * 0.005], d.pelvisDepth * 0.72),
    cone('spine', [B * 0.012, d.pelvisY + B * 0.01], [B * 0.004, d.chestBaseY], d.bellyDepth, d.bellyDepth * 0.95),
    ellipse('chest', [B * 0.012, lerp(d.chestBaseY, d.neckBaseY, 0.38)], d.chestDepth, (d.neckBaseY - d.chestBaseY) * 0.68),
    circle('chest', [-d.chestDepth * 0.35, d.shoulderY - B * 0.01], d.chestDepth * 0.6),
    cone('neck', [-B * 0.012, d.neckBaseY - B * 0.02], [B * 0.008, d.chinY + headH * 0.12], d.neckR * 1.1, d.neckR, { blend: d.blend * 0.7 }),
  ];
  const hd = d.headD / (headH * 0.86); // head depth relative to default
  const head = [
    ellipse('head', [-headH * 0.04, H - headH * 0.43], d.headD * 0.5, headH * 0.43),
    // jaw line from below the ear to the chin
    cone('head', [-headH * 0.08, H - headH * 0.6], [headH * 0.2 * hd, d.chinY + headH * 0.09], headH * 0.22, headH * 0.09),
    // face plane: forehead down to the mouth
    cone('head', [headH * 0.16 * hd, H - headH * 0.32], [headH * 0.22 * hd, H - headH * 0.78], headH * 0.22, headH * 0.13),
    circle('head', [headH * 0.4 * hd, H - headH * 0.56], headH * 0.055, { blend: headH * 0.05 }),
  ];

  const parts = [];
  for (const side of ['l', 'r']) {
    const L = limbs[side];
    const handDir = Math.atan2(L.handTip[1] - L.wrist[1], L.handTip[0] - L.wrist[0]);
    const arm = [
      cone(`upper_arm_${side}`, L.shoulder, L.elbow, d.rDeltoid, d.rElbow),
      cone(`forearm_${side}`, L.elbow, L.wrist, d.rElbow * 1.02, d.rWrist),
      cone(`forearm_${side}`, L.elbow, along(L.elbow, L.wrist, 0.35), d.rElbow, d.rForearm),
      cone(`hand_${side}`, L.wrist, along(L.wrist, L.handTip, 0.3), d.rWrist, d.handW * 0.6),
      ellipse(`hand_${side}`, along(L.wrist, L.handTip, 0.52), d.hand * 0.5, d.handW * 0.66, handDir),
    ];
    const calfC = add(along(L.knee, L.ankle, 0.3), [-d.rCalf * 0.3, 0]);
    const leg = [
      cone(`thigh_${side}`, L.hip, L.knee, d.rThigh, d.rKnee),
      cone(`shin_${side}`, L.knee, L.ankle, d.rKnee, d.rAnkle),
      cone(`shin_${side}`, [L.knee[0] - d.rKnee * 0.15, L.knee[1]], calfC, d.rKnee * 0.95, d.rCalf),
      cone(`shin_${side}`, calfC, L.ankle, d.rCalf, d.rAnkle),
      cone(`foot_${side}`, L.ankle, L.heel, d.rAnkle * 1.15, d.rHeel),
      cone(`foot_${side}`, L.heel, L.ball, d.rHeel, d.rBall),
      cone(`foot_${side}`, L.ankle, L.ball, d.rAnkle, d.rBall * 1.05),
      cone(`toe_${side}`, L.ball, L.toeTip, d.rBall, d.rToe),
    ];
    parts.push({ name: `arm_${side}`, prims: arm }, { name: `leg_${side}`, prims: leg, floor: 0 });
  }
  parts.push({ name: 'torso', prims: torso }, { name: 'head', prims: head });

  // far side (left) behind, near side (right) in front
  const order = ['arm_l', 'leg_l', 'torso', 'leg_r', 'head', 'arm_r'];
  const groups = [['arm_l'], ['leg_l'], ['torso', 'leg_r', 'head'], ['arm_r']];
  const shade = { arm_l: 1, leg_l: 1 };

  const feet = {};
  for (const side of ['l', 'r']) {
    const L = limbs[side];
    feet[side] = {
      ankle: L.ankle,
      heel: L.heel,
      ball: L.ball,
      footAngle: Math.atan2(L.ball[1] - L.ankle[1], L.ball[0] - L.ankle[0]),
      toeAngle: Math.atan2(L.toeTip[1] - L.ball[1], L.toeTip[0] - L.ball[0]),
      toeLen: Math.hypot(L.toeTip[0] - L.ball[0], L.toeTip[1] - L.ball[1]) + d.rToe,
    };
  }
  const ik = [
    { name: 'leg_l', upper: 'thigh_l', lower: 'shin_l', bend: 1 },
    { name: 'leg_r', upper: 'thigh_r', lower: 'shin_r', bend: 1 },
    { name: 'arm_l', upper: 'upper_arm_l', lower: 'forearm_l', bend: -1 },
    { name: 'arm_r', upper: 'upper_arm_r', lower: 'forearm_r', bend: -1 },
  ];
  return { bones, parts, order, groups, shade, feet, ik, joints: limbs };
}

// --------------------------------------------------------------- front view

function buildFront(d) {
  const { B, H, headH, headW } = d;
  const j = {
    rootLen: B * 0.12,
    pelvis: [0, d.pelvisY],
    waist: [0, d.waistY],
    chestBase: [0, d.chestBaseY],
    neckBase: [0, d.neckBaseY],
    headPivot: [0, d.chinY + headH * 0.2],
    crown: [0, H],
  };
  const bones = spineBones(j);
  const limbs = {};
  const hipJointHalf = Math.max(B * 0.058 * (d.hipHalf / (B * 0.105)), d.rThigh * 0.92);
  const alpha = 17 * DEG;
  for (const [side, s] of Object.entries(SIDES)) {
    const shoulder = [s * d.shoulderHalf, d.shoulderY];
    const down = (a) => [s * Math.sin(a), -Math.cos(a)];
    const elbow = add(shoulder, down(alpha).map((v) => v * d.upperArm));
    const wrist = add(elbow, down(alpha + 3 * DEG).map((v) => v * d.forearm));
    const handTip = add(wrist, down(alpha + 2 * DEG).map((v) => v * d.hand));
    const hip = [s * hipJointHalf, d.hipY];
    const knee = [s * hipJointHalf * 0.96, d.kneeY];
    const ankle = [s * hipJointHalf * 0.92, d.ankleH];
    const ball = [s * (hipJointHalf * 0.92 + B * 0.008), d.ankleH * 0.38];
    const toeTip = [s * (hipJointHalf * 0.92 + B * 0.012), d.ankleH * 0.12];
    limbs[side] = { clav: [s * B * 0.012, d.neckBaseY - B * 0.012], shoulder, elbow, wrist, handTip, hip, knee, ankle, ball, toeTip };
  }
  for (const side of ['l', 'r']) bones.push(...limbBones(side, limbs[side]));
  for (const side of ['l', 'r']) bones.push(...legBones(side, limbs[side]));

  const torso = [
    cone('hips', [-hipJointHalf, d.hipY + B * 0.01], [hipJointHalf, d.hipY + B * 0.01], Math.max(d.hipHalf - hipJointHalf, d.rThigh * 0.8), Math.max(d.hipHalf - hipJointHalf, d.rThigh * 0.8)),
    ellipse('hips', [0, d.pelvisY + B * 0.01], d.hipHalf * 0.92, B * 0.075),
    cone('spine', [0, d.pelvisY + B * 0.04], [0, d.chestBaseY], d.waistHalf * 1.05, d.waistHalf),
    ellipse('chest', [0, lerp(d.chestBaseY, d.neckBaseY, 0.38)], d.chestHalf, (d.neckBaseY - d.chestBaseY) * 0.62),
    cone('shoulder_l', [B * 0.005, d.neckBaseY - B * 0.015], limbs.l.shoulder, d.neckR * 1.25, d.rDeltoid * 0.95),
    cone('shoulder_r', [-B * 0.005, d.neckBaseY - B * 0.015], limbs.r.shoulder, d.neckR * 1.25, d.rDeltoid * 0.95),
    cone('neck', [0, d.neckBaseY - B * 0.02], [0, d.chinY + headH * 0.12], d.neckR * 1.08, d.neckR, { blend: d.blend * 0.7 }),
  ];
  const head = [
    ellipse('head', [0, H - headH * 0.44], headW * 0.5, headH * 0.44),
    cone('head', [0, H - headH * 0.5], [0, d.chinY + headH * 0.13], headW * 0.46, headH * 0.13),
    ellipse('head', [headW * 0.49, H - headH * 0.52], headH * 0.055, headH * 0.1, 0, { blend: headH * 0.03 }),
    ellipse('head', [-headW * 0.49, H - headH * 0.52], headH * 0.055, headH * 0.1, 0, { blend: headH * 0.03 }),
  ];

  const parts = [];
  for (const [side, s] of Object.entries(SIDES)) {
    const L = limbs[side];
    const dir = Math.atan2(L.handTip[1] - L.wrist[1], L.handTip[0] - L.wrist[0]);
    // perpendicular pointing back toward the body
    let inward = [-Math.sin(dir), Math.cos(dir)];
    if (Math.sign(inward[0]) === s) inward = [-inward[0], -inward[1]];
    const palm = add(L.wrist, polar(d.hand * 0.38, dir));
    const tip = add(L.wrist, polar(d.hand - d.handW * 0.55, dir));
    const thumbA = add(add(L.wrist, polar(d.hand * 0.16, dir)), inward.map((v) => v * d.handW * 0.55));
    const thumbB = add(add(L.wrist, polar(d.hand * 0.48, dir)), inward.map((v) => v * d.handW * 1.05));
    const arm = [
      cone(`upper_arm_${side}`, L.shoulder, L.elbow, d.rDeltoid, d.rElbow),
      cone(`forearm_${side}`, L.elbow, L.wrist, d.rElbow * 1.02, d.rWrist),
      cone(`forearm_${side}`, L.elbow, along(L.elbow, L.wrist, 0.35), d.rElbow, d.rForearm),
      cone(`hand_${side}`, L.wrist, palm, d.rWrist, d.handW * 0.9),
      cone(`hand_${side}`, palm, tip, d.handW * 0.88, d.handW * 0.55),
      cone(`hand_${side}`, thumbA, thumbB, d.handW * 0.34, d.handW * 0.27, { blend: d.blend * 0.5 }),
    ];
    const calfC = add(along(L.knee, L.ankle, 0.3), [s * d.rCalf * 0.15, 0]);
    const footC = [L.ankle[0] + s * B * 0.006, d.rHeel * 1.02];
    const leg = [
      cone(`thigh_${side}`, L.hip, L.knee, d.rThigh, d.rKnee),
      cone(`shin_${side}`, L.knee, L.ankle, d.rKnee, d.rAnkle),
      cone(`shin_${side}`, L.knee, calfC, d.rKnee, d.rCalf),
      cone(`shin_${side}`, calfC, L.ankle, d.rCalf, d.rAnkle),
      cone(`foot_${side}`, L.ankle, footC, d.rAnkle, d.rHeel * 1.1),
      ellipse(`foot_${side}`, footC, d.footW, d.rHeel * 1.02),
      ellipse(`toe_${side}`, [L.ankle[0] + s * B * 0.01, d.rToe * 1.15], d.footW * 0.92, d.rToe * 1.15),
    ];
    parts.push({ name: `arm_${side}`, prims: arm }, { name: `leg_${side}`, prims: leg, floor: 0 });
  }
  parts.push({ name: 'torso', prims: torso }, { name: 'head', prims: head });

  const order = ['leg_l', 'leg_r', 'torso', 'head', 'arm_l', 'arm_r'];
  const groups = [['leg_l', 'leg_r', 'torso', 'head'], ['arm_l'], ['arm_r']];
  const shade = {};

  const feet = {};
  for (const side of ['l', 'r']) {
    const L = limbs[side];
    const ground = [L.ankle[0], 0];
    feet[side] = {
      ankle: L.ankle,
      heel: ground,
      ball: ground,
      footAngle: Math.atan2(L.ball[1] - L.ankle[1], L.ball[0] - L.ankle[0]),
      toeAngle: Math.atan2(L.toeTip[1] - L.ball[1], L.toeTip[0] - L.ball[0]),
      toeLen: d.rToe,
    };
  }
  const ik = [
    { name: 'leg_l', upper: 'thigh_l', lower: 'shin_l', bend: 1 },
    { name: 'leg_r', upper: 'thigh_r', lower: 'shin_r', bend: -1 },
    { name: 'arm_l', upper: 'upper_arm_l', lower: 'forearm_l', bend: 1 },
    { name: 'arm_r', upper: 'upper_arm_r', lower: 'forearm_r', bend: -1 },
  ];
  return { bones, parts, order, groups, shade, feet, ik, joints: limbs };
}

/**
 * Build the body description for a view.
 * @returns {{ view, dims, bones, parts, order, groups, shade, feet, ik, mesh }}
 */
export function buildBody(params, view = 'side') {
  const dims = computeDims(params);
  const body = view === 'front' ? buildFront(dims) : buildSide(dims);
  const cell = Math.min(dims.H * 0.0055, dims.rWrist * 0.45) / params.detail;
  return {
    view: view === 'front' ? 'front' : 'side',
    dims,
    ...body,
    mesh: {
      cell,
      spacing: cell * 1.35,
      interior: cell * 4,
      blend: dims.blend,
      tau: dims.B * 0.012 * params.softness,
    },
  };
}
