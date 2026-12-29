import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import test from 'node:test'
import {fileURLToPath} from 'node:url'

const VERIFY = path.join(path.dirname(fileURLToPath(import.meta.url)), 'verify.mjs')
const NAMES = [
  'Hips', 'Spine', 'Chest', 'Head', 'LeftArm', 'LeftForeArm', 'LeftHand',
  'RightArm', 'RightForeArm', 'RightHand', 'LeftUpLeg', 'LeftLeg', 'LeftFoot',
  'LeftToeBase', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase', 'Root',
  'LeftClavicle', 'RightClavicle', 'Box',
]
const IDX = Object.fromEntries(NAMES.map((name, i) => [name, i]))

function buildGlb({contacts, leftFootX, flipLeftHand = false, fps = 30}) {
  const N = leftFootX.length
  const chunks = []
  const bufferViews = []
  const accessors = []
  let byteOffset = 0

  function pushBytes(typed, target) {
    const raw = Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength)
    const pad = (4 - (raw.length % 4)) % 4
    const view = {buffer: 0, byteOffset, byteLength: raw.length}
    if (target !== undefined) view.target = target
    const index = bufferViews.length
    bufferViews.push(view)
    chunks.push(raw)
    if (pad) chunks.push(Buffer.alloc(pad))
    byteOffset += raw.length + pad
    return index
  }

  function pushAccessor(typed, componentType, count, type, extra = {}) {
    const {target, ...rest} = extra
    const bufferView = pushBytes(typed, target)
    const index = accessors.length
    accessors.push({bufferView, componentType, count, type, ...rest})
    return index
  }

  // Three triangles (9 vertices): left sole at y=0, right sole at y=0, and Box spanning 0.2^3.
  const positions = new Float32Array([
    0, 0, 0,  0.02, 0, 0,  0, 0, 0.02,
    0, 0, 0,  0.02, 0, 0,  0, 0, 0.02,
    -0.1, -0.1, -0.1,  0.1, 0.1, 0.1,  0.1, -0.1, -0.1,
  ])
  const joints = new Uint8Array([
    IDX.LeftFoot, 0, 0, 0,  IDX.LeftFoot, 0, 0, 0,  IDX.LeftFoot, 0, 0, 0,
    IDX.RightFoot, 0, 0, 0, IDX.RightFoot, 0, 0, 0, IDX.RightFoot, 0, 0, 0,
    IDX.Box, 0, 0, 0,       IDX.Box, 0, 0, 0,       IDX.Box, 0, 0, 0,
  ])
  const weights = new Float32Array(9 * 4)
  for (let i = 0; i < 9; i++) weights[i * 4] = 1

  const ibm = new Float32Array(NAMES.length * 16)
  for (let i = 0; i < NAMES.length; i++) {
    ibm[i * 16 + 0] = 1
    ibm[i * 16 + 5] = 1
    ibm[i * 16 + 10] = 1
    ibm[i * 16 + 15] = 1
  }

  const posAcc = pushAccessor(positions, 5126, 9, 'VEC3', {
    target: 34962,
    min: [-0.1, -0.1, -0.1],
    max: [0.1, 0.1, 0.1],
  })
  const jointAcc = pushAccessor(joints, 5121, 9, 'VEC4', {target: 34962})
  const weightAcc = pushAccessor(weights, 5126, 9, 'VEC4', {target: 34962})
  const ibmAcc = pushAccessor(ibm, 5126, NAMES.length, 'MAT4')

  const times = new Float32Array(N)
  const lfTrans = new Float32Array(N * 3)
  for (let i = 0; i < N; i++) {
    times[i] = i / fps
    lfTrans[i * 3] = leftFootX[i]
  }
  const timeAcc = pushAccessor(times, 5126, N, 'SCALAR', {min: [times[0]], max: [times[N - 1]]})
  const lfAcc = pushAccessor(lfTrans, 5126, N, 'VEC3')

  const samplers = [{input: timeAcc, interpolation: 'LINEAR', output: lfAcc}]
  const channels = [{sampler: 0, target: {node: IDX.LeftFoot, path: 'translation'}}]

  if (flipLeftHand) {
    // Keep LeftHand's palm locked to the box at every integer frame while flipping 180 deg
    // around Y between frames 0 and 1 so the halfway sample (0.5) swings 0.055 m off the box.
    const lhTrans = new Float32Array(N * 3)
    const lhRot = new Float32Array(N * 4)
    for (let i = 0; i < N; i++) {
      const flipped = i >= 1
      lhTrans[i * 3 + 0] = flipped ? 0.205 : 0.095
      lhTrans[i * 3 + 1] = 0.1
      lhTrans[i * 3 + 2] = -0.086
      lhRot[i * 4 + 1] = flipped ? 1 : 0
      lhRot[i * 4 + 3] = flipped ? 0 : 1
    }
    const lhTransAcc = pushAccessor(lhTrans, 5126, N, 'VEC3')
    const lhRotAcc = pushAccessor(lhRot, 5126, N, 'VEC4')
    samplers.push({input: timeAcc, interpolation: 'LINEAR', output: lhTransAcc})
    channels.push({sampler: 1, target: {node: IDX.LeftHand, path: 'translation'}})
    samplers.push({input: timeAcc, interpolation: 'LINEAR', output: lhRotAcc})
    channels.push({sampler: 2, target: {node: IDX.LeftHand, path: 'rotation'}})
  }

  // With scale=1, box_size=[0.2,0.2,0.2], Box at [0,0.1,0]:
  // palm targets are [+/-0.15, 0.1, -0.086]; palm offset is [+/-0.055, 0, 0].
  const nodes = NAMES.map((name) => {
    if (name === 'Box') return {name, translation: [0, 0.1, 0]}
    if (name === 'LeftHand') return {name, translation: [0.095, 0.1, -0.086]}
    if (name === 'RightHand') return {name, translation: [-0.095, 0.1, -0.086]}
    return {name}
  })
  // Parent all joints under Root so the skin has a single common root node.
  nodes[IDX.Root].children = NAMES.map((_, i) => i).filter((i) => i !== IDX.Root)
  const skinNodeIndex = nodes.length
  nodes.push({name: 'Kite_Skin', mesh: 0, skin: 0})

  const bin = Buffer.concat(chunks)
  const gltf = {
    asset: {version: '2.0'},
    scene: 0,
    scenes: [{nodes: [IDX.Root, skinNodeIndex]}],
    nodes,
    meshes: [{primitives: [{attributes: {POSITION: posAcc, JOINTS_0: jointAcc, WEIGHTS_0: weightAcc}}]}],
    skins: [{inverseBindMatrices: ibmAcc, skeleton: IDX.Root, joints: NAMES.map((_, i) => i)}],
    animations: [{
      name: 'carry',
      samplers,
      channels,
      extras: {
        fps,
        spec: {name: 'carry', scale: 1, box_size: [0.2, 0.2, 0.2], distance: 0},
        contacts,
      },
    }],
    buffers: [{byteLength: bin.length}],
    bufferViews,
    accessors,
  }

  let jsonBuf = Buffer.from(JSON.stringify(gltf), 'utf8')
  const jsonPad = (4 - (jsonBuf.length % 4)) % 4
  if (jsonPad) jsonBuf = Buffer.concat([jsonBuf, Buffer.alloc(jsonPad, 0x20)])

  const total = 12 + 8 + jsonBuf.length + 8 + bin.length
  const header = Buffer.alloc(12)
  header.writeUInt32LE(0x46546c67, 0)
  header.writeUInt32LE(2, 4)
  header.writeUInt32LE(total, 8)
  const jsonHdr = Buffer.alloc(8)
  jsonHdr.writeUInt32LE(jsonBuf.length, 0)
  jsonHdr.writeUInt32LE(0x4e4f534a, 4)
  const binHdr = Buffer.alloc(8)
  binHdr.writeUInt32LE(bin.length, 0)
  binHdr.writeUInt32LE(0x004e4942, 4)
  return Buffer.concat([header, jsonHdr, jsonBuf, binHdr, bin])
}

function runVerify(dir, name, opts) {
  const file = path.join(dir, name + '.glb')
  fs.writeFileSync(file, buildGlb(opts))
  let stdout
  let status = 0
  try {
    stdout = execFileSync(process.execPath, [VERIFY, file], {encoding: 'utf8'})
  } catch (err) {
    status = err.status
    stdout = err.stdout
  }
  const report = JSON.parse(stdout)
  const asset = report.assets[0]
  assert.equal(asset.validator.errors, 0, JSON.stringify(asset.validator.messages))
  return {status, report, clip: asset.clips[0], codes: asset.failures.map((f) => f.code)}
}

const SLIDE = [0, 0.05, 0.1, 0.15, 0.2]
const TWO_STEPS = [0, 0, 0.1, 0.2, 0.2]
const STILL = [0, 0, 0, 0, 0]

test('coalesces adjacent and unsorted foot contact intervals before measuring drift', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-verify-test-'))
  try {
    const base = {right: [[0, 5]], grip: [[0, 5]]}
    const canonical = runVerify(dir, 'canonical', {leftFootX: SLIDE, contacts: {...base, left: [[0, 5]]}})
    const split = runVerify(dir, 'split', {
      leftFootX: SLIDE,
      contacts: {...base, left: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]},
    })
    const unsorted = runVerify(dir, 'unsorted', {
      leftFootX: SLIDE,
      contacts: {...base, left: [[3, 5], [0, 3]]},
    })

    for (const [label, res] of [['canonical', canonical], ['split', split], ['unsorted', unsorted]]) {
      assert.equal(res.status, 1, label)
      assert.deepEqual(res.codes, ['drift'], label)
      assert.equal(res.clip.metrics.foot_drift_m, 0.2, label)
    }
  } finally {
    fs.rmSync(dir, {recursive: true, force: true})
  }
})

test('resets drift across a real gap between separate footsteps', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-verify-test-'))
  try {
    const res = runVerify(dir, 'gap', {
      leftFootX: TWO_STEPS,
      contacts: {left: [[0, 2], [3, 5]], right: [[0, 5]], grip: [[0, 5]]},
    })
    assert.equal(res.status, 0, JSON.stringify(res.clip.failures))
    assert.equal(res.clip.metrics.foot_drift_m, 0)
  } finally {
    fs.rmSync(dir, {recursive: true, force: true})
  }
})

test('rejects overlapping, empty, and invalid contact intervals while reporting merged drift', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-verify-test-'))
  try {
    const base = {right: [[0, 5]], grip: [[0, 5]]}
    const overlap = runVerify(dir, 'overlap', {
      leftFootX: SLIDE,
      contacts: {...base, left: [[0, 3], [2, 5]]},
    })
    assert.equal(overlap.status, 1)
    assert.deepEqual(overlap.codes, ['contacts_left', 'drift'])
    assert.equal(overlap.clip.metrics.foot_drift_m, 0.2)

    for (const [name, left] of [
      ['empty_list', []],
      ['empty_range', [[2, 2]]],
      ['inverted', [[3, 1]]],
      ['negative', [[-1, 2]]],
      ['oob', [[0, 6]]],
      ['non_int', [[0.5, 2]]],
    ]) {
      const res = runVerify(dir, name, {leftFootX: STILL, contacts: {...base, left}})
      assert.equal(res.status, 1, name)
      assert.ok(res.codes.includes('contacts_left'), `${name}: ${JSON.stringify(res.codes)}`)
    }
  } finally {
    fs.rmSync(dir, {recursive: true, force: true})
  }
})

test('checks halfway grip samples across adjacent split grip intervals', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-verify-test-'))
  try {
    const base = {left: [[0, 5]], right: [[0, 5]]}
    const canonical = runVerify(dir, 'grip_canonical', {
      leftFootX: STILL,
      flipLeftHand: true,
      contacts: {...base, grip: [[0, 5]]},
    })
    const split = runVerify(dir, 'grip_split', {
      leftFootX: STILL,
      flipLeftHand: true,
      contacts: {...base, grip: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]},
    })
    assert.equal(canonical.status, 1)
    assert.deepEqual(canonical.codes, ['grip_half'])
    assert.equal(split.status, 1)
    assert.deepEqual(split.codes, ['grip_half'])
    assert.equal(split.clip.metrics.grip_half_m, canonical.clip.metrics.grip_half_m)
  } finally {
    fs.rmSync(dir, {recursive: true, force: true})
  }
})
