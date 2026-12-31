#!/usr/bin/env node
// Independent runtime probe for a box-carry GLB. Reads the asset and any companion .motion.
//   node scripts/performance/verify.mjs [--tol 0.006] paths...
// Half-open contact intervals [a,b): integer a..b-1 are locked; a halfway
// sample is checked only when both neighbours are locked (no edge transition).
import fs from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import validator from 'gltf-validator'
import {AnimationMixer, LoopOnce, Quaternion, Vector3} from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'

const NAMES = [
  'Hips', 'Spine', 'Chest', 'Head', 'LeftArm', 'LeftForeArm', 'LeftHand',
  'RightArm', 'RightForeArm', 'RightHand', 'LeftUpLeg', 'LeftLeg', 'LeftFoot',
  'LeftToeBase', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase', 'Root',
  'LeftClavicle', 'RightClavicle', 'Box',
]
const HAND = {left: ['LeftHand', 1], right: ['RightHand', -1]}
const FOOT = {left: new Set(['LeftFoot', 'LeftToeBase']), right: new Set(['RightFoot', 'RightToeBase'])}
const BOX = new Set(['Box'])
const MAX_SAMPLES = 901
const DEFAULT_TOL = 0.006
const vec = (x = 0, y = 0, z = 0) => new Vector3(x, y, z)
const round = (x) => Number.isFinite(x) ? Number(x.toFixed(6)) : null
const finite = (x) => typeof x === 'number' && Number.isFinite(x)
const runAt = (runs, frame) => runs.findIndex(([a, b]) => frame >= a && frame < b)
const locked = (runs, frame) => runAt(runs, frame) >= 0
const lockedHalf = (runs, i) => {
  const before = runAt(runs, i)
  return before >= 0 && before === runAt(runs, i + 1)
}
// Merge adjacent, overlapping, and unsorted half-open [a, b) intervals after
// validation so split spans of one uninterrupted contact do not reset anchors
// or skip halfway samples.
function coalesceRuns(runs) {
  const sorted = runs.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const merged = []
  for (const [a, b] of sorted) {
    if (b <= a) continue
    const last = merged[merged.length - 1]
    if (last && a <= last[1]) last[1] = Math.max(last[1], b)
    else merged.push([a, b])
  }
  return merged
}
function parseArgs(argv) {
  const opts = {tol: DEFAULT_TOL, files: []}
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--tol') opts.tol = Number(argv[++i])
    else if (argv[i].startsWith('--')) throw new Error('unknown option ' + argv[i])
    else opts.files.push(argv[i])
  }
  if (!finite(opts.tol) || opts.tol < 0) throw new Error('--tol needs a non-negative number')
  return opts
}

function findGlbs(inputs) {
  const files = []
  for (const input of inputs) {
    const stat = fs.statSync(input)
    if (!stat.isDirectory()) files.push(input)
    else for (const name of fs.readdirSync(input).sort()) {
      if (/\.glb$/i.test(name)) files.push(path.join(input, name))
    }
  }
  return [...new Set(files)]
}

function jsonChunk(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (bytes.length < 12 || view.getUint32(0, true) !== 0x46546c67) throw new Error('not a GLB')
  let offset = 12
  while (offset + 8 <= bytes.length) {
    const length = view.getUint32(offset, true)
    const type = view.getUint32(offset + 4, true)
    if (type === 0x4e4f534a) {
      const text = new TextDecoder().decode(bytes.subarray(offset + 8, offset + 8 + length)).trim()
      return JSON.parse(text)
    }
    offset += 8 + length
  }
  throw new Error('GLB has no JSON chunk')
}

// Normalized share of a vertex's skinning weight assigned to `names` across all
// influence slots (not only slot 0), matching the directed verifier's > 0.5 rule.
function boneSetWeight(mesh, index, names) {
  const {skinIndex, skinWeight} = mesh.geometry.attributes
  if (!skinIndex || !skinWeight) return 0
  const bones = mesh.skeleton.bones
  const slots = Math.min(skinIndex.itemSize, skinWeight.itemSize)
  let matched = 0
  let total = 0
  for (let k = 0; k < slots; k++) {
    const w = skinWeight.getComponent(index, k)
    if (!(w > 0)) continue
    total += w
    const bone = bones[skinIndex.getComponent(index, k)]
    if (bone && names.has(bone.name)) matched += w
  }
  return total > 0 ? matched / total : 0
}

// A direct capture need not have any contacts. When it does, compare the
// decoded plant intervals to the native mask and sample through each lock.
function plantProbe(meshes, nodes, extras, count) {
  const contacts = extras.contacts ?? {}
  const flags = new Uint8Array(count)
  const active = []
  const keys = ['left','right','left_pad','right_pad']
  const joints = ['LeftFoot','RightFoot','LeftToeBase','RightToeBase']
  for (const [bit,side] of keys.entries()) {
    const foot = nodes[joints[bit]]
    for (const [start,stop] of contacts[side] ?? []) {
      if (!Number.isInteger(start) || !Number.isInteger(stop) || start<0 || start>=stop || stop>count) {
        throw Error('invalid direct foot contact interval')
      }
      for(let f=start; f<stop; f++) {
        if (flags[f] & (1 << bit)) throw Error('overlapping foot contact intervals')
        if (bit >= 2 && flags[f] & (1 << (bit-2))) throw Error('flat and toe support overlap')
        flags[f] |= 1 << bit
      }
    }
    if (!contacts[side]?.length) continue
    const target = bit < 2 ? FOOT[side] : new Set([joints[bit]])
    const vertices = []
    for (const mesh of meshes) {
      const {skinIndex} = mesh.geometry.attributes
      if (!skinIndex) continue
      for (let i = 0; i < skinIndex.count; i++) {
        if (boneSetWeight(mesh, i, target) > 0.5) vertices.push([mesh, i])
      }
    }
    // The built-in rigid boot has a toe node but no separate pad skin.
    if (!vertices.length && (bit < 2 || extras.spec.skin === 'mannequin')) {
      throw Error(`no skinned vertices on ${side} foot`)
    }
    active.push({bit,vertices,foot})
  }
  let slip = 0, gap = 0, padSlip = 0, padGap = 0
  function check(time, nativeFlag) {
    const i = Math.floor(time)
    if (Number.isInteger(time) && (flags[i] & 3)!==nativeFlag) throw Error(`contact mismatch at ${time}`)
    const held = flags[i] & flags[Math.ceil(time)]
    for(const side of active){
      const mask = 1 << side.bit
      if (!(held & mask)) continue
      let bottom = Infinity
      const ankle = side.foot.getWorldPosition(vec())
      if (!i || !(flags[i-1] & mask)) {
        if (Number.isInteger(time)) side.anchor = ankle
      }
      const drift = ankle.distanceTo(side.anchor)
      if (side.bit < 2) slip = Math.max(slip, drift)
      else padSlip = Math.max(padSlip, drift)
      for (const [mesh,index] of side.vertices) {
        bottom = Math.min(bottom,mesh.getVertexPosition(index,vec()).applyMatrix4(mesh.matrixWorld).y)
      }
      if (side.bit < 2) gap = Math.max(gap,Math.abs(bottom))
      else if (side.vertices.length) padGap = Math.max(padGap,Math.abs(bottom))
    }
  }
  function metrics(tol) {
    if (!finite(slip) || !finite(gap) || slip>tol || gap>tol) throw Error(`plant drift ${slip} m, sole gap ${gap} m`)
    if (!finite(padSlip) || !finite(padGap) || padSlip>tol || padGap>tol) throw Error(`toe drift ${padSlip} m, toe gap ${padGap} m`)
    const result = {planted_frames:flags.filter(f => f & 3).length,ankle_drift_m:round(slip),sole_gap_m:round(gap)}
    const pads = flags.filter(f => f & 12).length
    if (pads) {
      result.toe_support_frames = pads
      result.toe_drift_m = round(padSlip)
      if (active.some(side => side.bit >= 2 && side.vertices.length)) result.toe_gap_m = round(padGap)
    }
    return result
  }
  return {check, metrics, active: active.length > 0}
}

// The native track intentionally ends at the wrists. For an articulated
// mannequin, compare the decoded finger quaternions to the solve sidecar.
function fingerProbe(file, scene, meshes, extras, count) {
  if (!extras.spec.fingers) return null
  const {hands} = JSON.parse(fs.readFileSync(path.join(path.dirname(file), 'fit.json'), 'utf8'))
  if (hands?.rotvec?.length !== count || hands?.joints?.length !== 30) {
    throw Error('missing finger samples in fit.json')
  }
  const bones = []
  for (const side of ['Left', 'Right']) {
    for (const digit of ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']) {
      let parent = scene.getObjectByName(`${side}Hand`)
      for (let link=1; link<=3; link++) {
        const name = `${side}Hand${digit}${link}`
        const bone = scene.getObjectByName(name)
        if (hands.joints[bones.length] !== name || bone?.parent !== parent ||
            !meshes.some(m => m.skeleton.bones.includes(bone))) {
          throw Error(`invalid finger chain at ${name}`)
        }
        bones.push(bone)
        parent = bone
      }
    }
  }
  const expected = new Quaternion()
  let error = 0
  return {
    check(frame) {
      for (const [i, bone] of bones.entries()) {
        const axis = vec().fromArray(hands.rotvec[frame][i])
        const angle = axis.length()
        expected.setFromAxisAngle(axis.normalize(), angle)
        error = Math.max(error, expected.angleTo(bone.quaternion.clone().normalize()))
      }
    },
    metrics() {
      if (!finite(error) || error > 1e-4) throw Error(`finger mismatch ${error} rad`)
      return {finger_joints: bones.length, max_finger_error_rad:round(error)}
    },
  }
}

async function inspect(file, tol) {
  const asset = {path: file, ok: false, bytes: 0, validator: null, nodes: 0, clips: [], failures: []}
  const fail = (code, message, data = {}) => asset.failures.push({code, message, ...data})
  let bytes
  try {
    bytes = fs.readFileSync(file)
  } catch (error) {
    fail('read', String(error.message || error))
    return asset
  }
  asset.bytes = bytes.length

  try {
    const issues = (await validator.validateBytes(new Uint8Array(bytes))).issues
    asset.validator = {
      errors: issues.numErrors,
      warnings: issues.numWarnings,
      infos: issues.numInfos,
      messages: issues.messages.slice(0, 8).map((m) => m.code + ': ' + m.message),
    }
    if (issues.numErrors > 0) fail('khronos', 'Khronos validator reported errors', {errors: issues.numErrors})
  } catch (error) {
    fail('khronos', 'Khronos validator failed: ' + (error.message || error))
  }

  let json
  let gltf
  try {
    json = jsonChunk(bytes)
    const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)
    gltf = await new GLTFLoader().parseAsync(buffer, '')
  } catch (error) {
    fail('load', 'could not load GLB: ' + (error.message || error))
    return asset
  }
  const scene = gltf.scene
  if (!scene || !Array.isArray(json.scenes) || json.scenes.length === 0) {
    fail('scene', 'GLB has no scene')
    return asset
  }
  scene.updateMatrixWorld(true)
  const nodes = Object.fromEntries(NAMES.map((name) => [name, scene.getObjectByName(name)]))
  const direct = json.animations?.length === 1 && json.animations[0].extras?.spec?.mode === 'direct'
  const missing = NAMES.filter((name) => !nodes[name] && !(direct && name === 'Box'))
  asset.nodes = Object.values(nodes).filter(Boolean).length
  if (missing.length) fail('nodes', 'missing standard joints', {missing})
  const skinRoot = scene.getObjectByName('Kite_Skin')
  const meshes = []
  if (skinRoot) skinRoot.traverse((object) => { if (object.isSkinnedMesh) meshes.push(object) })
  if (!meshes.length) fail('skin', 'Kite_Skin must contain a skinned mesh')
  if (missing.length || !meshes.length) return asset

  if (direct) {
    // Compare the decoded runtime hierarchy with the independent native
    // position stream, not just the keys written by the GLB serializer.
    try {
      const companion = file.slice(0,-path.extname(file).length) + '.motion'
      const [header,...rows] = fs.readFileSync(companion,'utf8').trim().split('\n')
      const [version,count,rate,joints] = header.split(' ')
      const fps = Number(rate)
      const [clip] = gltf.animations
      if (version !== 'motion1' || Number(count) !== rows.length || Number(joints) !== NAMES.length ||
          !(fps > 0) || fps !== json.animations[0].extras.fps ||
          Math.abs(clip.duration - (rows.length-1)/fps) > 1e-4) throw Error('capture clocks differ')
      const mixer = new AnimationMixer(scene)
      const action = mixer.clipAction(clip).setLoop(LoopOnce,1)
      action.clampWhenFinished = true
      action.play()
      const plant = plantProbe(meshes, nodes, json.animations[0].extras, rows.length)
      const fingers = fingerProbe(file, scene, meshes, json.animations[0].extras, rows.length)
      if (fingers) asset.nodes += 30
      let error = 0
      for (const [frame,row] of rows.entries()) {
        mixer.setTime(frame/fps)
        scene.updateMatrixWorld(true)
        const values = row.trim().split(/\s+/).map(Number)
        if (values.length !== NAMES.length*3+1 || !values.every(finite)) throw Error('invalid motion row')
        plant.check(frame,values[0])
        fingers?.check(frame)
        for (const [j,name] of NAMES.slice(0,-1).entries()) {
          const observed = nodes[name].getWorldPosition(vec())
          error = Math.max(error,observed.distanceTo(vec().fromArray(values,1+3*j)))
        }
        if (plant.active && frame+1<rows.length) {
          mixer.setTime((frame+.5)/fps)
          scene.updateMatrixWorld(true)
          plant.check(frame+.5)
        }
      }
      if (!finite(error) || error > 1e-4) fail('round_trip','decoded positions differ from motion stream',{error})
      asset.clips.push({name:clip.name,fps,samples:rows.length,duration:round(clip.duration),max_joint_error_m:round(error),...plant.metrics(tol),...fingers?.metrics()})
      asset.ok = asset.failures.length === 0
    } catch (err) {
      fail('direct',err.message)
    }
    return asset
  }

  const feet = {left: [], right: []}
  for (const mesh of meshes) {
    const {position} = mesh.geometry.attributes
    if (!position) continue
    for (let i = 0; i < position.count; i++) {
      for (const side of ['left', 'right']) {
        if (boneSetWeight(mesh, i, FOOT[side]) > 0.5) feet[side].push({mesh, index: i})
      }
    }
  }
  if (!feet.left.length || !feet.right.length) fail('soles', 'no foot vertices found')

  // Check the whole carton in its bind frame, including labels and tape.
  const min = vec(Infinity, Infinity, Infinity)
  const max = vec(-Infinity, -Infinity, -Infinity)
  for (const mesh of meshes) {
    const {position} = mesh.geometry.attributes
    if (!position) continue
    for (let i = 0; i < position.count; i++) {
      if (boneSetWeight(mesh, i, BOX) <= 0.5) continue
      const point = vec().fromBufferAttribute(position, i)
      min.min(point)
      max.max(point)
    }
  }
  const bind = []
  scene.traverse((object) => bind.push([object, object.position.clone(), object.quaternion.clone()]))
  const rawAnimations = json.animations || []
  if (!gltf.animations.length) fail('animation', 'expected a carrier animation')

  for (let animationIndex = 0; animationIndex < gltf.animations.length; animationIndex++) {
    const clip = gltf.animations[animationIndex]
    const raw = rawAnimations[animationIndex] || {}
    const extras = raw.extras || {}
    const spec = extras.spec
    const fps = extras.fps
    const contacts = extras.contacts
    const report = {name: spec?.name || clip.name, fps, samples: 0, duration: round(clip.duration), metrics: {}, failures: []}
    const clipFail = (code, message, data = {}) => report.failures.push({code, message, ...data})
    const finish = () => {
      report.ok = report.failures.length === 0
      asset.failures.push(...report.failures.map((failure) => ({...failure, clip: report.name})))
      asset.clips.push(report)
    }

    if (!spec || !contacts || typeof contacts !== 'object' || Array.isArray(contacts) || !Number.isInteger(fps) || fps <= 0) {
      clipFail('extras', 'animation needs fps, spec and contacts')
      finish()
      continue
    }
    const scale = Number(spec.scale)
    const size = Array.isArray(spec.box_size) ? spec.box_size.map(Number) : null
    if (!(scale > 0) || !size || size.length !== 3 || !size.every((x) => x > 0)) {
      clipFail('spec', 'spec needs positive scale and box_size')
      finish()
      continue
    }
    const extent = max.clone().sub(min).toArray()
    if (extent.some((x,i)=> !finite(x) || Math.abs(x-size[i])>.003)) {
      clipFail('carton','skinned carton size does not match controls',{extent,expected:size})
    }
    const N = Math.max(0, ...clip.tracks.map((track) => track.times.length))
    report.samples = N
    if (N < 2 || N > MAX_SAMPLES) {
      clipFail('samples', 'sample count must be 2..' + MAX_SAMPLES, {samples: N})
      finish()
      continue
    }
    if (Math.abs(clip.duration - (N - 1) / fps) > 1e-4) {
      clipFail('duration', 'duration must be (N-1)/fps', {duration: round(clip.duration), expected: round((N - 1) / fps)})
    }
    const runs = {}
    const flags = new Uint8Array(N)
    let contactsValid = true
    for (const [bit, key] of ['left', 'right', 'grip'].entries()) {
      const value = contacts[key]
      const ok = Array.isArray(value) && value.every((run) => Array.isArray(run) && run.length === 2 &&
        Number.isInteger(run[0]) && Number.isInteger(run[1]) && run[0] >= 0 && run[0] < run[1] && run[1] <= N)
      if (!ok) {
        clipFail('contacts_' + key, 'contacts must be [a,b) inside 0..' + N)
        runs[key] = []
        contactsValid = false
        continue
      }
      const mask = 1 << bit
      let overlap = false
      for (const [a, b] of value) {
        for (let f = a; f < b; f++) {
          if (flags[f] & mask) overlap = true
          flags[f] |= mask
        }
      }
      if (overlap) {
        clipFail('contacts_' + key, 'contact intervals must not overlap')
        contactsValid = false
      } else if (key !== 'grip' && !value.length) {
        clipFail('contacts_' + key, 'no ' + key + ' foot contact interval')
        contactsValid = false
      }
      runs[key] = coalesceRuns(value)
    }
    if (contactsValid) {
      const unsupported = flags.findIndex((flag) => !(flag & 3))
      if (unsupported >= 0) {
        clipFail('contacts_support', 'no planted foot at frame ' + unsupported, {frame: unsupported})
      }
      const ext = path.extname(file)
      const companion = (ext ? file.slice(0, -ext.length) : file) + '.motion'
      if (gltf.animations.length === 1 && fs.existsSync(companion)) {
        try {
          const [header, ...rows] = fs.readFileSync(companion, 'utf8').trim().split('\n')
          const [version, count, rate, joints] = header.split(' ')
          if (version !== 'motion1' || Number(count) !== N || rows.length !== N ||
              Number(joints) !== NAMES.length || Number(rate) !== fps) {
            clipFail('contacts_motion', 'companion motion header does not match clip')
          } else {
            for (let f = 0; f < N; f++) {
              const parts = rows[f].trim().split(/\s+/)
              const nativeFlag = Number(parts[0])
              if (parts.length !== NAMES.length * 3 + 1 || !Number.isInteger(nativeFlag) || nativeFlag < 0) {
                clipFail('contacts_motion', 'invalid companion motion row at frame ' + f, {frame: f})
                break
              }
              if (nativeFlag !== flags[f]) {
                clipFail('contacts_motion', 'contact mismatch with companion motion at frame ' + f, {
                  frame: f, expected: nativeFlag, actual: flags[f],
                })
                break
              }
            }
          }
        } catch (err) {
          clipFail('contacts_motion', 'could not read companion motion: ' + (err.message || err))
        }
      }
    }
    if ((raw.samplers || []).some((sampler) => sampler.interpolation === 'STEP')) {
      clipFail('interpolation', 'STEP interpolation cannot be sampled halfway')
    }
    const rootChannel = (raw.channels || []).some((channel) =>
      json.nodes?.[channel.target?.node]?.name === 'Root' && channel.target?.path === 'translation')

    for (const [object, position, quaternion] of bind) {
      object.position.copy(position)
      object.quaternion.copy(quaternion)
    }
    scene.updateMatrixWorld(true)
    const mixer = new AnimationMixer(scene)
    const action = mixer.clipAction(clip)
    action.setLoop(LoopOnce, 1)
    action.clampWhenFinished = true
    action.play()

    const sample = (time) => {
      action.paused = false // clampWhenFinished paused the last seek to the endpoint.
      mixer.setTime(time)
      scene.updateMatrixWorld(true)
      for (const mesh of meshes) mesh.skeleton.update()
      const root = nodes.Root.getWorldPosition(vec())
      const box = nodes.Box.getWorldPosition(vec())
      const corners = [[-1, -1], [-1, 1], [1, -1], [1, 1]].map(([sx, sz]) =>
        nodes.Box.localToWorld(vec(sx * size[0] / 2, -size[1] / 2, sz * size[2] / 2)))
      const sole = {left: Infinity, right: Infinity}
      for (const side of ['left', 'right']) {
        for (const {mesh, index} of feet[side]) {
          sole[side] = Math.min(sole[side], mesh.getVertexPosition(index, vec()).applyMatrix4(mesh.matrixWorld).y)
        }
      }
      const palm = {}
      const target = {}
      for (const side of ['left', 'right']) {
        const [name, sign] = HAND[side]
        palm[side] = nodes[name].localToWorld(vec(sign * 0.055 * scale, 0, 0))
        target[side] = nodes.Box.localToWorld(vec(sign * (size[0] / 2 + 0.05 * scale), 0, -0.43 * size[2]))
      }
      const ankle = {}
      for (const side of ['left','right']) ankle[side] = nodes[side === 'left' ? 'LeftFoot' : 'RightFoot'].getWorldPosition(vec())
      return {root, box, corners, sole, palm, target, ankle}
    }

    const poses = []
    for (let i = 0; i < N; i++) poses.push(sample(i / fps))
    const metrics = {grip: 0, gripHalf: 0, sole: 0, soleHalf: 0, soleMin: Infinity,
      restGap: 0, restFlat: 0, creep: 0, rootY: 0, rootTravel: 0}
    let drift = 0
    function checkPlant(pose, frame) {
      for (const side of ['left', 'right']) {
        for (const [a,b] of runs[side]) {
          if (frame >= a && frame <= b-1) drift = Math.max(drift, pose.ankle[side].distanceTo(poses[a].ankle[side]))
        }
      }
    }
    const rest = (frame) => !locked(runs.grip, frame)
    const measureRest = (pose) => {
      const y = pose.corners.map((corner) => corner.y)
      metrics.restGap = Math.max(metrics.restGap, Math.abs(Math.min(...y)))
      metrics.restFlat = Math.max(metrics.restFlat, Math.max(...y) - Math.min(...y))
    }
    const restStart = []
    const creepFrom = (box, anchor) => {
      metrics.creep = Math.max(metrics.creep, Math.hypot(box.x - anchor.x, box.z - anchor.z))
    }
    for (let i = 0; i < N; i++) {
      const pose = poses[i]
      checkPlant(pose, i)
      metrics.rootY = Math.max(metrics.rootY, Math.abs(pose.root.y))
      metrics.soleMin = Math.min(metrics.soleMin, pose.sole.left, pose.sole.right)
      metrics.rootTravel = Math.max(metrics.rootTravel, Math.hypot(pose.root.x - poses[0].root.x, pose.root.z - poses[0].root.z))
      for (const side of ['left', 'right']) {
        if (locked(runs[side], i)) metrics.sole = Math.max(metrics.sole, Math.abs(pose.sole[side]))
      }
      if (locked(runs.grip, i)) {
        for (const side of ['left', 'right']) metrics.grip = Math.max(metrics.grip, pose.palm[side].distanceTo(pose.target[side]))
      } else {
        restStart[i] = i > 0 && !locked(runs.grip, i - 1) ? restStart[i - 1] : i
        measureRest(pose)
        creepFrom(pose.box, poses[restStart[i]].box)
      }
    }
    for (let i = 0; i < N - 1; i++) {
      const pose = sample((i + 0.5) / fps)
      checkPlant(pose, i + .5)
      metrics.rootY = Math.max(metrics.rootY, Math.abs(pose.root.y))
      metrics.soleMin = Math.min(metrics.soleMin, pose.sole.left, pose.sole.right)
      for (const side of ['left', 'right']) {
        if (lockedHalf(runs[side], i)) metrics.soleHalf = Math.max(metrics.soleHalf, Math.abs(pose.sole[side]))
      }
      if (lockedHalf(runs.grip, i)) {
        for (const side of ['left', 'right']) metrics.gripHalf = Math.max(metrics.gripHalf, pose.palm[side].distanceTo(pose.target[side]))
      } else if (rest(i) && rest(i + 1)) {
        measureRest(pose)
        creepFrom(pose.box, poses[restStart[i]].box)
      }
    }

    if (metrics.grip > tol) clipFail('grip', 'palms leave box sides', {value: round(metrics.grip), limit: tol})
    if (metrics.gripHalf > tol) clipFail('grip_half', 'grip drift at halfway sample', {value: round(metrics.gripHalf), limit: tol})
    if (metrics.sole > tol) clipFail('sole_plant', 'planted sole misses floor', {value: round(metrics.sole), limit: tol})
    if (metrics.soleHalf > tol) clipFail('sole_plant_half', 'planted sole misses floor halfway', {value: round(metrics.soleHalf), limit: tol})
    if (metrics.soleMin < -tol) clipFail('sole_clearance', 'sole below floor', {value: round(metrics.soleMin), limit: -tol})
    if (metrics.restGap > tol) clipFail('box_rest', 'unheld box not on floor', {value: round(metrics.restGap), limit: tol})
    if (metrics.restFlat > tol) clipFail('box_flat', 'unheld box not flat', {value: round(metrics.restFlat), limit: tol})
    if (metrics.creep > tol) clipFail('box_creep', 'unheld box creeps', {value: round(metrics.creep), limit: tol})
    if (metrics.rootY > tol) clipFail('root_ground', 'Root leaves the ground', {value: round(metrics.rootY), limit: tol})
    if (metrics.rootTravel > tol && !rootChannel) clipFail('root_motion', 'Root travel without translation channel', {value: round(metrics.rootTravel)})

    if (drift > tol) clipFail('drift', 'foot moves during a plant', {value:round(drift),limit:tol})
    if (!runs.grip.length) clipFail('grip', 'no pickup interval')
    if (!finite(spec.distance) || spec.distance < 0) {
      clipFail('distance', 'spec.distance must be a finite non-negative number')
    } else if (!(Math.abs(metrics.rootTravel - spec.distance) <= tol)) {
      clipFail('distance', 'wrong root travel', {value: round(metrics.rootTravel), expected: spec.distance, limit: tol})
    }
    report.metrics = {
      foot_drift_m: round(drift),
      grip_m: round(metrics.grip), grip_half_m: round(metrics.gripHalf),
      sole_plant_m: round(metrics.sole), sole_half_m: round(metrics.soleHalf), sole_min_m: round(metrics.soleMin),
      box_rest_gap_m: round(metrics.restGap), box_flat_m: round(metrics.restFlat), box_creep_m: round(metrics.creep),
      root_y_m: round(metrics.rootY), root_travel_m: round(metrics.rootTravel), half_samples: N - 1,
    }
    mixer.stopAllAction()
    finish()
  }
  asset.ok = asset.failures.length === 0
  return asset
}

async function main() {
  let opts
  try {
    opts = parseArgs(process.argv.slice(2))
  } catch (error) {
    process.stdout.write(JSON.stringify({ok: false, error: error.message}) + '\n')
    process.exitCode = 2
    return
  }
  let files
  try {
    files = findGlbs(opts.files)
  } catch (error) {
    process.stdout.write(JSON.stringify({ok: false, error: error.message}) + '\n')
    process.exitCode = 2
    return
  }
  if (!files.length) {
    process.stdout.write(JSON.stringify({ok: false, error: 'no .glb files'}) + '\n')
    process.exitCode = 2
    return
  }
  const assets = []
  for (const file of files) assets.push(await inspect(file, opts.tol))
  const report = {tool: 'scripts/performance/verify.mjs', ok: assets.every((asset) => asset.ok), tolerance_m: opts.tol, assets}
  process.stdout.write(JSON.stringify(report, null, 2) + '\n')
  process.exitCode = report.ok ? 0 : 1
}

await main()
