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

function buildGlb({
  contacts, leftFootX, rootZ, flipLeftHand = false, fps = 30, spec, rawDistanceJson,
  extraTris = [], secondSkin,
}) {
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

  // Three base triangles (9 vertices): left sole at y=0, right sole at y=0, and Box spanning 0.2^3.
  const posList = [
    0, 0, 0,  0.02, 0, 0,  0, 0, 0.02,
    0, 0, 0,  0.02, 0, 0,  0, 0, 0.02,
    -0.1, -0.1, -0.1,  0.1, 0.1, 0.1,  0.1, -0.1, -0.1,
  ]
  const jointList = [
    IDX.LeftFoot, 0, 0, 0,  IDX.LeftFoot, 0, 0, 0,  IDX.LeftFoot, 0, 0, 0,
    IDX.RightFoot, 0, 0, 0, IDX.RightFoot, 0, 0, 0, IDX.RightFoot, 0, 0, 0,
    IDX.Box, 0, 0, 0,       IDX.Box, 0, 0, 0,       IDX.Box, 0, 0, 0,
  ]
  const weightList = []
  for (let i = 0; i < 9; i++) weightList.push(1, 0, 0, 0)
  for (const tri of extraTris) {
    posList.push(0, tri.y, 0,  0.02, tri.y, 0,  0, tri.y, 0.02)
    for (let k = 0; k < 3; k++) {
      jointList.push(...tri.joints)
      weightList.push(...tri.weights)
    }
  }
  const vertCount = posList.length / 3
  const positions = new Float32Array(posList)
  const joints = new Uint8Array(jointList)
  const weights = new Float32Array(weightList)
  const pMin = [Infinity, Infinity, Infinity]
  const pMax = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < vertCount; i++) {
    for (let c = 0; c < 3; c++) {
      const v = positions[i * 3 + c]
      if (v < pMin[c]) pMin[c] = v
      if (v > pMax[c]) pMax[c] = v
    }
  }

  const ibm = new Float32Array(NAMES.length * 16)
  for (let i = 0; i < NAMES.length; i++) {
    ibm[i * 16 + 0] = 1
    ibm[i * 16 + 5] = 1
    ibm[i * 16 + 10] = 1
    ibm[i * 16 + 15] = 1
  }

  const posAcc = pushAccessor(positions, 5126, vertCount, 'VEC3', {
    target: 34962,
    min: pMin,
    max: pMax,
  })
  const jointAcc = pushAccessor(joints, 5121, vertCount, 'VEC4', {target: 34962})
  const weightAcc = pushAccessor(weights, 5126, vertCount, 'VEC4', {target: 34962})
  const ibmAcc = pushAccessor(ibm, 5126, NAMES.length, 'MAT4')

  const times = new Float32Array(N)
  const lfTrans = new Float32Array(N * 3)
  for (let i = 0; i < N; i++) {
    times[i] = i / fps
    lfTrans[i * 3] = leftFootX[i]
    if (rootZ) lfTrans[i * 3 + 2] = -rootZ[i]
  }
  const timeAcc = pushAccessor(times, 5126, N, 'SCALAR', {min: [times[0]], max: [times[N - 1]]})
  const lfAcc = pushAccessor(lfTrans, 5126, N, 'VEC3')

  const samplers = [{input: timeAcc, interpolation: 'LINEAR', output: lfAcc}]
  const channels = [{sampler: 0, target: {node: IDX.LeftFoot, path: 'translation'}}]

  if (rootZ) {
    // Move Root (carrying Box and hands) while counter-translating both feet so plants stay fixed.
    const rootTrans = new Float32Array(N * 3)
    const rfTrans = new Float32Array(N * 3)
    for (let i = 0; i < N; i++) {
      rootTrans[i * 3 + 2] = rootZ[i]
      rfTrans[i * 3 + 2] = -rootZ[i]
    }
    const rootAcc = pushAccessor(rootTrans, 5126, N, 'VEC3')
    const rfAcc = pushAccessor(rfTrans, 5126, N, 'VEC3')
    channels.push({sampler: samplers.length, target: {node: IDX.Root, path: 'translation'}})
    samplers.push({input: timeAcc, interpolation: 'LINEAR', output: rootAcc})
    channels.push({sampler: samplers.length, target: {node: IDX.RightFoot, path: 'translation'}})
    samplers.push({input: timeAcc, interpolation: 'LINEAR', output: rfAcc})
  }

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
  const meshes = [{primitives: [{attributes: {POSITION: posAcc, JOINTS_0: jointAcc, WEIGHTS_0: weightAcc}}]}]
  const skins = [{inverseBindMatrices: ibmAcc, skeleton: IDX.Root, joints: NAMES.map((_, i) => i)}]
  let skinNodeIndex
  if (secondSkin) {
    const sPos = []
    const sJoints = []
    const sWeights = []
    for (const tri of secondSkin.tris) {
      if (tri.positions) sPos.push(...tri.positions)
      else sPos.push(0, tri.y, 0,  0.02, tri.y, 0,  0, tri.y, 0.02)
      for (let k = 0; k < 3; k++) {
        sJoints.push(...tri.joints)
        sWeights.push(...tri.weights)
      }
    }
    const sCount = sPos.length / 3
    const sPosArr = new Float32Array(sPos)
    const sMin = [Infinity, Infinity, Infinity]
    const sMax = [-Infinity, -Infinity, -Infinity]
    for (let i = 0; i < sCount; i++) {
      for (let c = 0; c < 3; c++) {
        const v = sPosArr[i * 3 + c]
        if (v < sMin[c]) sMin[c] = v
        if (v > sMax[c]) sMax[c] = v
      }
    }
    const sPosAcc = pushAccessor(sPosArr, 5126, sCount, 'VEC3', {target: 34962, min: sMin, max: sMax})
    const sJointAcc = pushAccessor(new Uint8Array(sJoints), 5121, sCount, 'VEC4', {target: 34962})
    const sWeightAcc = pushAccessor(new Float32Array(sWeights), 5126, sCount, 'VEC4', {target: 34962})
    meshes.push({primitives: [{attributes: {POSITION: sPosAcc, JOINTS_0: sJointAcc, WEIGHTS_0: sWeightAcc}}]})
    skins.push({inverseBindMatrices: ibmAcc, skeleton: IDX.Root, joints: secondSkin.joints})
    const firstIdx = nodes.length
    nodes.push({name: 'Kite_Skin_0', mesh: 0, skin: 0})
    const secondIdx = nodes.length
    nodes.push({name: 'Kite_Skin_1', mesh: 1, skin: 1})
    skinNodeIndex = nodes.length
    nodes.push({name: 'Kite_Skin', children: [firstIdx, secondIdx]})
  } else {
    skinNodeIndex = nodes.length
    nodes.push({name: 'Kite_Skin', mesh: 0, skin: 0})
  }

  const bin = Buffer.concat(chunks)
  const resolvedSpec = spec ?? {name: 'carry', scale: 1, box_size: [0.2, 0.2, 0.2], distance: 0}
  const gltf = {
    asset: {version: '2.0'},
    scene: 0,
    scenes: [{nodes: [IDX.Root, skinNodeIndex]}],
    nodes,
    meshes,
    skins,
    animations: [{
      name: 'carry',
      samplers,
      channels,
      extras: {
        fps,
        spec: rawDistanceJson !== undefined ? {...resolvedSpec, distance: '__RAW_DISTANCE__'} : resolvedSpec,
        contacts,
      },
    }],
    buffers: [{byteLength: bin.length}],
    bufferViews,
    accessors,
  }

  let jsonText = JSON.stringify(gltf)
  if (rawDistanceJson !== undefined) jsonText = jsonText.replace('"__RAW_DISTANCE__"', rawDistanceJson)
  let jsonBuf = Buffer.from(jsonText, 'utf8')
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

function writeDirectMotion(file, leftFootX, flags, fps = 30) {
  const lines = [`motion1 ${leftFootX.length} ${fps} ${NAMES.length}`]
  for (let f = 0; f < leftFootX.length; f++) {
    const row = [flags[f]]
    for (const name of NAMES) {
      if (name === 'LeftFoot') row.push(leftFootX[f], 0, 0)
      else if (name === 'LeftHand') row.push(0.095, 0.1, -0.086)
      else if (name === 'RightHand') row.push(-0.095, 0.1, -0.086)
      else if (name === 'Box') row.push(0, 0.1, 0)
      else row.push(0, 0, 0)
    }
    lines.push(row.join(' '))
  }
  fs.writeFileSync(file, lines.join('\n') + '\n')
}

function runDirectVerify(dir, name, {contacts, flags, extraTris = [], skin, args = []}) {
  const leftFootX = flags.map(() => 0)
  const file = path.join(dir, name + '.glb')
  const spec = skin ? {mode: 'direct', skin} : {mode: 'direct'}
  fs.writeFileSync(file, buildGlb({contacts, leftFootX, spec, extraTris}))
  writeDirectMotion(path.join(dir, name + '.motion'), leftFootX, flags)
  let stdout
  let status = 0
  try {
    stdout = execFileSync(process.execPath, [VERIFY, ...args, file], {encoding: 'utf8'})
  } catch (err) {
    status = err.status
    stdout = err.stdout
  }
  const report = JSON.parse(stdout)
  const asset = report.assets[0]
  assert.equal(asset.validator.errors, 0, JSON.stringify(asset.validator.messages))
  return {status, asset, clip: asset.clips[0], codes: asset.failures.map((f) => f.code)}
}

test('direct verify checks blended and non-zero-slot planted sole vertices', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-verify-direct-'))
  try {
    const contacts = {left: [[0, 3]]}
    const flags = [1, 1, 1]

    // Clear controls at y = 0 pass with sole_gap_m = 0.
    const rigidClear = runDirectVerify(dir, 'rigid_clear', {contacts, flags})
    assert.equal(rigidClear.status, 0, JSON.stringify(rigidClear.asset.failures))
    assert.equal(rigidClear.clip.sole_gap_m, 0)

    const mixedClear = runDirectVerify(dir, 'mixed_clear', {
      contacts, flags,
      extraTris: [{y: 0, joints: [IDX.LeftFoot, IDX.LeftToeBase, 0, 0], weights: [0.98, 0.02, 0, 0]}],
    })
    assert.equal(mixedClear.status, 0, JSON.stringify(mixedClear.asset.failures))
    assert.equal(mixedClear.clip.sole_gap_m, 0)

    // Below-floor (-60 mm) rigid, blended Foot+ToeBase, and non-zero-slot foot vertices all reject.
    const sunkCases = [
      ['rigid_sunk', {y: -0.06, joints: [IDX.LeftFoot, 0, 0, 0], weights: [1, 0, 0, 0]}],
      ['blended_98_2', {y: -0.06, joints: [IDX.LeftFoot, IDX.LeftToeBase, 0, 0], weights: [0.98, 0.02, 0, 0]}],
      ['blended_slot1', {y: -0.06, joints: [IDX.LeftToeBase, IDX.LeftFoot, 0, 0], weights: [0.02, 0.98, 0, 0]}],
      ['foot_slot2', {y: -0.06, joints: [0, 0, IDX.LeftFoot, 0], weights: [0, 0, 1, 0]}],
      ['foot_slot3_leg', {y: -0.06, joints: [IDX.LeftLeg, 0, 0, IDX.LeftFoot], weights: [0.2, 0, 0, 0.8]}],
    ]
    for (const [label, tri] of sunkCases) {
      const res = runDirectVerify(dir, label, {contacts, flags, extraTris: [tri]})
      assert.equal(res.status, 1, `${label} should reject`)
      assert.deepEqual(res.codes, ['direct'], label)
      const match = res.asset.failures[0].message.match(/sole gap ([0-9.eE+-]+) m/)
      assert.ok(match, `${label}: ${res.asset.failures[0].message}`)
      assert.ok(Math.abs(Number(match[1]) - 0.06) < 1e-5, `${label}: ${match[1]}`)

      const loose = runDirectVerify(dir, label + '_loose', {
        contacts, flags, extraTris: [tri], args: ['--tol', '0.1'],
      })
      assert.equal(loose.status, 0, label)
      assert.equal(loose.clip.sole_gap_m, 0.06, label)
    }

    // Shin-dominant (70% LeftLeg + 30% LeftFoot) vertex is not pulled into the planted sole.
    const shin = runDirectVerify(dir, 'shin_dominant', {
      contacts, flags,
      extraTris: [{y: -0.06, joints: [IDX.LeftLeg, IDX.LeftFoot, 0, 0], weights: [0.7, 0.3, 0, 0]}],
    })
    assert.equal(shin.status, 0, JSON.stringify(shin.asset.failures))
    assert.equal(shin.clip.sole_gap_m, 0)

    // Toe-pad support includes blended toe-dominant vertices in non-zero slots,
    // while a rigid boot without toe skin still passes without a toe_gap_m metric.
    const padSunk = runDirectVerify(dir, 'pad_sunk', {
      contacts: {left_pad: [[0, 3]]},
      flags: [0, 0, 0],
      skin: 'mannequin',
      extraTris: [
        {y: 0, joints: [IDX.LeftToeBase, 0, 0, 0], weights: [1, 0, 0, 0]},
        {y: -0.06, joints: [IDX.LeftFoot, IDX.LeftToeBase, 0, 0], weights: [0.2, 0.8, 0, 0]},
      ],
    })
    assert.equal(padSunk.status, 1)
    assert.deepEqual(padSunk.codes, ['direct'])
    const padMatch = padSunk.asset.failures[0].message.match(/toe gap ([0-9.eE+-]+) m/)
    assert.ok(padMatch && Math.abs(Number(padMatch[1]) - 0.06) < 1e-5, padSunk.asset.failures[0].message)

    const rigidBootPad = runDirectVerify(dir, 'rigid_boot_pad', {
      contacts: {left_pad: [[0, 3]]},
      flags: [0, 0, 0],
    })
    assert.equal(rigidBootPad.status, 0, JSON.stringify(rigidBootPad.asset.failures))
    assert.equal(rigidBootPad.clip.toe_gap_m, undefined)
  } finally {
    fs.rmSync(dir, {recursive: true, force: true})
  }
})

test('directed verify requires a finite non-negative numeric spec.distance', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-verify-dist-'))
  try {
    const contacts = {left: [[0, 5]], right: [[0, 5]], grip: [[0, 5]]}
    const baseSpec = {name: 'carry', scale: 1, box_size: [0.2, 0.2, 0.2]}

    // Valid zero and positive distances pass.
    const zero = runVerify(dir, 'zero', {leftFootX: STILL, contacts, spec: {...baseSpec, distance: 0}})
    assert.equal(zero.status, 0, JSON.stringify(zero.clip.failures))
    assert.equal(zero.clip.metrics.root_travel_m, 0)

    const move = [0, 0.25, 0.5, 0.5, 0.5]
    const positive = runVerify(dir, 'positive', {
      leftFootX: STILL, rootZ: move, contacts, spec: {...baseSpec, distance: 0.5},
    })
    assert.equal(positive.status, 0, JSON.stringify(positive.clip.failures))
    assert.equal(positive.clip.metrics.root_travel_m, 0.5)

    // Missing, null, non-numeric, NaN (serialized to null in JSON), and negative values reject.
    const invalid = [
      ['missing', {...baseSpec}],
      ['undefined', {...baseSpec, distance: undefined}],
      ['null', {...baseSpec, distance: null}],
      ['nan_json', {...baseSpec, distance: Number.NaN}],
      ['str_zero', {...baseSpec, distance: '0'}],
      ['str_empty', {...baseSpec, distance: ''}],
      ['str_abc', {...baseSpec, distance: 'abc'}],
      ['bool_false', {...baseSpec, distance: false}],
      ['bool_true', {...baseSpec, distance: true}],
      ['object', {...baseSpec, distance: {}}],
      ['array_empty', {...baseSpec, distance: []}],
      ['array_zero', {...baseSpec, distance: [0]}],
      ['neg_within_tol', {...baseSpec, distance: -0.001}],
      ['neg_one', {...baseSpec, distance: -1}],
    ]
    for (const [label, spec] of invalid) {
      const res = runVerify(dir, label, {leftFootX: STILL, contacts, spec})
      assert.equal(res.status, 1, `${label} should reject`)
      assert.deepEqual(res.codes, ['distance'], label)
      assert.equal(res.report.ok, false, label)
    }

    // Numeric string matching actual positive travel and wrong numeric travel both reject.
    const strMatch = runVerify(dir, 'str_match', {
      leftFootX: STILL, rootZ: move, contacts, spec: {...baseSpec, distance: '0.5'},
    })
    assert.equal(strMatch.status, 1, 'str_match should reject')
    assert.deepEqual(strMatch.codes, ['distance'])

    const mismatch = runVerify(dir, 'mismatch', {
      leftFootX: STILL, rootZ: move, contacts, spec: {...baseSpec, distance: 1.0},
    })
    assert.equal(mismatch.status, 1, 'mismatch should reject')
    assert.deepEqual(mismatch.codes, ['distance'])

    // JSON overflow literals parse to +/-Infinity in JS and must reject.
    for (const [label, rawDistanceJson] of [['pos_inf', '1e309'], ['neg_inf', '-1e309']]) {
      const res = runVerify(dir, label, {leftFootX: STILL, contacts, spec: baseSpec, rawDistanceJson})
      assert.equal(res.status, 1, `${label} should reject`)
      assert.deepEqual(res.codes, ['distance'], label)
    }
  } finally {
    fs.rmSync(dir, {recursive: true, force: true})
  }
})

test('directed verify resolves foot and carton joints per skinned mesh skeleton order', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-verify-twoskin-'))
  try {
    const contacts = {left: [[0, 5]], right: [[0, 5]], grip: [[0, 5]]}
    const swapFoot = NAMES.map((_, i) => i)
    swapFoot[IDX.Hips] = IDX.LeftFoot
    swapFoot[IDX.LeftFoot] = IDX.Hips

    // Clean control: skin 2 swaps LeftFoot (local slot 0) and Hips (local slot 12) at y = 0.
    const clean = runVerify(dir, 'clean', {
      leftFootX: STILL,
      contacts,
      secondSkin: {
        joints: swapFoot,
        tris: [{y: 0, joints: [0, 0, 0, 0], weights: [1, 0, 0, 0]}],
      },
    })
    assert.equal(clean.status, 0, JSON.stringify(clean.clip.failures))
    assert.equal(clean.clip.metrics.sole_min_m, 0)

    // LeftFoot sole vertex at local slot 0 sitting 60 mm below the floor must reject.
    const sunk = runVerify(dir, 'sunk_skin2', {
      leftFootX: STILL,
      contacts,
      secondSkin: {
        joints: swapFoot,
        tris: [{y: -0.06, joints: [0, 0, 0, 0], weights: [1, 0, 0, 0]}],
      },
    })
    assert.equal(sunk.status, 1, 'sunk_skin2 should reject')
    assert.deepEqual(sunk.codes, ['sole_plant', 'sole_plant_half', 'sole_clearance'])
    assert.equal(sunk.clip.metrics.sole_min_m, -0.06)

    // Hips vertex at local slot 12 (LeftFoot's slot in skin 1) must not be treated as a sole.
    const hipsAtOldFootSlot = runVerify(dir, 'hips_slot12', {
      leftFootX: STILL,
      contacts,
      secondSkin: {
        joints: swapFoot,
        tris: [{y: -0.06, joints: [IDX.LeftFoot, 0, 0, 0], weights: [1, 0, 0, 0]}],
      },
    })
    assert.equal(hipsAtOldFootSlot.status, 0, JSON.stringify(hipsAtOldFootSlot.clip.failures))
    assert.equal(hipsAtOldFootSlot.clip.metrics.sole_min_m, 0)

    // Carton bounds also resolve Box per skin: swapping Box (local slot 0) and Hips catches oversize Box.
    const swapBox = NAMES.map((_, i) => i)
    swapBox[IDX.Hips] = IDX.Box
    swapBox[IDX.Box] = IDX.Hips
    const bigBox = runVerify(dir, 'box_skin2', {
      leftFootX: STILL,
      contacts,
      secondSkin: {
        joints: swapBox,
        tris: [{
          positions: [-0.2, -0.1, -0.1,  0.2, 0.1, 0.1,  0.2, -0.1, -0.1],
          joints: [0, 0, 0, 0],
          weights: [1, 0, 0, 0],
        }],
      },
    })
    assert.equal(bigBox.status, 1, 'box_skin2 should reject')
    assert.deepEqual(bigBox.codes, ['carton'])
  } finally {
    fs.rmSync(dir, {recursive: true, force: true})
  }
})

function buildJsonOnlyGlb(gltf) {
  let jsonBuf = Buffer.from(JSON.stringify(gltf), 'utf8')
  const pad = (4 - (jsonBuf.length % 4)) % 4
  if (pad) jsonBuf = Buffer.concat([jsonBuf, Buffer.alloc(pad, 0x20)])
  const header = Buffer.alloc(12)
  header.writeUInt32LE(0x46546c67, 0)
  header.writeUInt32LE(2, 4)
  header.writeUInt32LE(12 + 8 + jsonBuf.length, 8)
  const jsonHdr = Buffer.alloc(8)
  jsonHdr.writeUInt32LE(jsonBuf.length, 0)
  jsonHdr.writeUInt32LE(0x4e4f534a, 4)
  return Buffer.concat([header, jsonHdr, jsonBuf])
}

test('reports sceneless GLBs in structured JSON while preserving earlier batch assets', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bs-verify-sceneless-'))
  try {
    const valid = path.join(dir, '01_valid.glb')
    const noScenes = path.join(dir, '02_no_scenes.glb')
    const emptyScenes = path.join(dir, '03_empty_scenes.glb')
    const badSceneIdx = path.join(dir, '04_bad_scene_idx.glb')
    const contacts = {left: [[0, 5]], right: [[0, 5]], grip: [[0, 5]]}
    fs.writeFileSync(valid, buildGlb({leftFootX: STILL, contacts}))
    fs.writeFileSync(noScenes, buildJsonOnlyGlb({asset: {version: '2.0'}}))
    fs.writeFileSync(emptyScenes, buildJsonOnlyGlb({asset: {version: '2.0'}, scenes: []}))
    fs.writeFileSync(badSceneIdx, buildJsonOnlyGlb({asset: {version: '2.0'}, scene: 1, scenes: [{}]}))

    let stdout = ''
    let status = 0
    try {
      stdout = execFileSync(process.execPath, [VERIFY, valid, noScenes, emptyScenes, badSceneIdx], {encoding: 'utf8'})
    } catch (err) {
      status = err.status
      stdout = err.stdout
    }
    assert.equal(status, 1)
    assert.ok(stdout.length > 0, 'expected JSON report on stdout')
    const report = JSON.parse(stdout)
    assert.equal(report.ok, false)
    assert.equal(report.assets.length, 4)
    assert.equal(report.assets[0].path, valid)
    assert.equal(report.assets[0].ok, true)
    assert.equal(report.assets[1].path, noScenes)
    assert.equal(report.assets[1].ok, false)
    assert.ok(report.assets[1].failures.some((f) => f.code === 'scene'))
    assert.equal(report.assets[2].path, emptyScenes)
    assert.equal(report.assets[2].ok, false)
    assert.ok(report.assets[2].failures.some((f) => f.code === 'scene'))
    assert.equal(report.assets[3].path, badSceneIdx)
    assert.equal(report.assets[3].ok, false)
    assert.ok(report.assets[3].failures.some((f) => f.code === 'scene'))
  } finally {
    fs.rmSync(dir, {recursive: true, force: true})
  }
})
