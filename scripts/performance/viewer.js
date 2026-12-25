import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'

const $ = id => document.getElementById(id)
const live = document.documentElement.dataset.live === '1'
const library = JSON.parse($('library').textContent)
const titles = {light:'Light', heavy:'Heavy', oversized:'Oversized', mini:'Half scale', exhausted:'Exhausted', custom:'Custom'}
const phases = ['Reach', 'Lift', 'Carry', 'Set down', 'Recover']
const metrics = {
  shoulder_accel: x => `${x.toFixed(1)} rad/s²`,
  moment_nm: x => `${x.toFixed(1)} Nm`,
  effort: x => `${(100*x).toFixed(0)}%`,
  margin_m: x => `${(100*x).toFixed(1)} cm`,
}
const fields = [
  ['mass_kg','Box mass',.1,30,.1,'kg'], ['size','Box size',.5,2,.05,'×'],
  ['scale','Body scale',.5,1.4,.05,'×'], ['fatigue','Fatigue',0,1,.05,''],
  ['distance','Travel',.65,3,.05,'m'], ['tempo','Tempo',.65,1.35,.05,'×'],
  ['exaggeration','Exaggeration',.5,1.4,.05,'×'], ['anticipation','Anticipation',0,1,.05,''],
]
let current, playing=true, time=0, index=0, last=0, lastFrame=-1, request=0, helperVisible=false
let fit=true, pivotZ=0
const canvas=$('stage'), graph=$('graph')
const renderer=new T.WebGLRenderer({canvas, antialias:true})
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFShadowMap
renderer.setPixelRatio(Math.min(2,devicePixelRatio))
const scene=new T.Scene(), camera=new T.PerspectiveCamera(33,1,.04,55)
scene.background=new T.Color(0x272e37)
scene.fog=new T.FogExp2(0x272e37,.105)
const orbit=new OrbitControls(camera,canvas)
orbit.enableDamping=true
orbit.enablePan=false
orbit.maxPolarAngle=Math.PI*.49
orbit.minDistance=.95
orbit.maxDistance=11
function resize() {
  const w=canvas.clientWidth,h=canvas.clientHeight
  renderer.setSize(w,h,false)
  camera.aspect=w/h
  camera.updateProjectionMatrix()
  graph.width=graph.clientWidth*2
  graph.height=graph.clientHeight*2
  lastFrame=-1
}
const observer=new ResizeObserver(resize)
observer.observe(canvas)
observer.observe(graph)
resize()
const light=new T.DirectionalLight(0xffefd6,2.55)
light.position.set(3,6,4)
light.castShadow=true
Object.assign(light.shadow.camera,{top:4,left:-4,bottom:-4,right:4,near:.1,far:15})
light.shadow.camera.updateProjectionMatrix()
light.shadow.mapSize.set(2048,2048)
light.shadow.normalBias=.003
light.shadow.bias=-.00006
const rim=new T.DirectionalLight(0xc5dbff,3.2)
rim.position.set(-3,4,-3)
scene.add(light,rim,new T.HemisphereLight(0xf6f7ff,0xc2b19d,1.55))
const floor=new T.Mesh(new T.PlaneGeometry(80,80), new T.MeshStandardMaterial({color:0x535e6b,roughness:1}))
floor.rotation.x=-Math.PI/2
floor.position.y=-.002
floor.receiveShadow=true
scene.add(floor)
const grid=new T.GridHelper(16,64,0x888e95,0x7a8692)
grid.material.transparent=true
grid.material.opacity=.29
scene.add(grid)
const dot=new T.Mesh(new T.SphereGeometry(.032,16,12), new T.MeshBasicMaterial({color:0x7adcc6,depthTest:false}))
const footMark=new T.Mesh(new T.RingGeometry(.054,.065,32),dot.material)
footMark.rotation.x=-Math.PI/2
const plumb=new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(),new T.Vector3(0,1,0)]),
                        new T.LineBasicMaterial({color:0x7adcc6,depthTest:false}))
const balance=new T.Group()
balance.add(dot,footMark,plumb)
balance.visible=false
balance.renderOrder=4
scene.add(balance)
function resetView() {
  const s=current.data.spec.scale
  const depth=Math.max(4.0,3.75/camera.aspect)*s + (fit?0:current.data.spec.distance*.8)
  pivotZ=(fit?current.root.position.z:current.data.spec.distance*.5)+.21*s
  orbit.target.set(0,.89*s,pivotZ)
  camera.position.copy(orbit.target).addScaledVector(new T.Vector3(-.79,.26,.62),depth)
  orbit.update()
}
async function load(data) {
  const bytes=Uint8Array.from(atob(data.glb),c=>c.charCodeAt(0))
  const {scene:model,animations:[animation]}=await new GLTFLoader().parseAsync(bytes.buffer,'')
  const mixer=new T.AnimationMixer(model)
  const action=mixer.clipAction(animation)
  action.setLoop(T.LoopOnce,1)
  action.clampWhenFinished=true
  action.play()
  model.traverse(o=>{if(o.isMesh){o.castShadow=o.receiveShadow=true;o.frustumCulled=false}})
  const helper=new T.SkeletonHelper(model)
  helper.material.depthTest=false
  helper.renderOrder=3
  return {data,model,helper,action,mixer,bytes,root:model.getObjectByName('Root'),duration:animation.duration}
}
function dispose(item) {
  scene.remove(item.model,item.helper)
  item.mixer.stopAllAction()
  item.model.traverse(o=>{if(o.isMesh){o.geometry.dispose();o.material.dispose();o.skeleton?.dispose()}})
  item.helper.dispose()
}
// A reference skeleton rides the active root and matches its action phase,
// not its absolute time. An exhausted lift can be longer than a light one.
let reference
if(library.length>1){
  load(library[0]).then(item=>{
    reference=item
    scene.add(item.model,item.helper)
    item.model.visible=false
    item.helper.visible=false
    item.helper.material.vertexColors=false
    item.helper.material.color.setHex(0x84e6e1)
    item.helper.material.transparent=true
    item.helper.material.opacity=.7
    $('compare').hidden=false
    $('compare').title='Reference skeleton: '+library[0].spec.name
  })
}
toggle('compare',v=>{reference.helper.visible=v})
function switchTo(next,keepPhase=false) {
  // Compare at the same semantic beat even when the performances have different lengths.
  const ticket=++request
  const [stage,u]=current&&keepPhase&&time<current.duration?position(current.data,time):[0,0]
  load(library[next]).then(item=>{
    if(ticket!==request){dispose(item);return}
    if(current){
      if(keepPhase&&!playing&&time>=current.duration)play(true)
      dispose(current)
    }
    current=item
    index=next
    scene.add(item.model,item.helper)
    item.helper.visible=helperVisible
    const {data}=item, {spec,summary}=data
    const beats=Object.values(data.beats)
    time=T.MathUtils.lerp(beats[stage],beats[stage+1],u)/summary.fps
    item.mixer.setTime(time)
    $('title').textContent=titles[spec.name]||spec.name
    $('caption').textContent=`${spec.mass_kg} kg  ·  ${spec.box_size.map(x=>Math.round(100*x)).join(' × ')} cm`
    $('steps').textContent=data.steps
    $('moment').textContent=metrics.moment_nm(summary.moment_nm.max)
    $('feedback').textContent=live?'Adjust a control to direct another take.':'Offline replay · Edit with bloodshot performance studio.'
    $('status').style.display='none'
    lastFrame=-1
    resetView()
    fieldsUI(spec)
    tabs()
  }).catch(error=>notify(error.message))
}
function notify(msg){$('status').textContent=msg;$('status').style.display='block'}
function tabs(){
  $('takes').replaceChildren(...library.map((data,i)=>{
    const button=document.createElement('button')
    button.textContent=titles[data.spec.name]||data.spec.name
    button.ariaPressed=String(i===index)
    button.onclick=()=>switchTo(i,true)
    return button
  }))
}
function position(data,seconds){
  const n=seconds*data.summary.fps, beats=Object.values(data.beats)
  let stage=0
  while(stage<4&&n>=beats[stage+1])stage++
  return [stage,T.MathUtils.clamp((n-beats[stage])/(beats[stage+1]-beats[stage]),0,1)]
}
let draft
function fieldsUI(spec){
  draft={...spec}
  $('mode').textContent=live?'Live':'Baked'
  $('apply').hidden=!live
  $('controls').replaceChildren(...fields.map(([key,title,min,max,step,suffix])=>{
    const field=document.createElement('div')
    field.className='field'
    field.innerHTML=`<div class="row"><label for="${key}">${title}</label><output></output></div><input id="${key}" type="range">`
    const slider=field.querySelector('input'),label=field.querySelector('output')
    const baseSize=spec.box_size[0]/.38
    Object.assign(slider,{min,max,step,value:key==='size'?baseSize:spec[key],disabled:!live})
    function update(){
      const value=Number(slider.value)
      slider.style.setProperty('--pct',`${100*(value-min)/(max-min)}%`)
      label.textContent=Number(value.toFixed(2))+(suffix==='×'?suffix:` ${suffix}`)
    }
    slider.oninput=()=>{
      update()
      if(key==='size')draft.box_size=spec.box_size.map(x=>+(x*slider.value/baseSize).toFixed(5))
      else draft[key]=+slider.value
      draft.name='custom'
      $('feedback').textContent='Pending changes · Compile to inspect the new motion.'
    }
    update()
    return field
  }))
}
$('apply').onclick=async()=>{
  $('apply').disabled=true
  const stamp=request
  $('feedback').textContent='Solving contacts and baking the rig…'
  try{
    const r=await fetch('/direct',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...draft,name:'custom'})})
    const result=await r.json()
    if(stamp!==request)return
    if(!r.ok)throw new Error(result.error)
    const slot=library.findIndex(d=>d.spec.name==='custom')
    if(slot<0)library.push(result)
    else library[slot]=result
    switchTo(slot<0?library.length-1:slot,true)
  }catch(e){$('feedback').textContent=e.message}
  finally{$('apply').disabled=false}
}
function download(value,name,type){
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob([value],{type}))
  link.download=name
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
$('save').onclick=()=>download(current.bytes,current.data.spec.name+'.glb','model/gltf-binary')
$('direction').onclick=()=>download(JSON.stringify(draft,null,2),draft.name+'.direction.json','application/json')
function toggle(id,change){
  $(id).onclick=()=>{const enabled=$(id).ariaPressed!=='true';$(id).ariaPressed=String(enabled);change(enabled)}
}
toggle('balance',v=>balance.visible=v)
toggle('skeleton',v=>{helperVisible=v;current.helper.visible=v})
toggle('follow',v=>{fit=v;resetView()})
$('reset').onclick=resetView
function play(v){playing=v;$('play').textContent=v?'Pause':'Play'}
$('play').onclick=()=>{if(time>=current.duration)time=0;play(!playing)}
$('curve').onchange=()=>{lastFrame=-1}
$('peak').onclick=()=>{
  const {summary,curves}=current.data, name=$('curve').value
  play(false)
  const values=curves[name]
  time=values.indexOf((name==='margin_m'?Math.min:Math.max)(...values))/summary.fps
}
const inset=112
function seek(event){
  play(false)
  time=current.duration*T.MathUtils.clamp((2*event.offsetX-inset)/(graph.width-inset-15),0,1)
}
graph.onpointerdown=e=>{graph.setPointerCapture(e.pointerId);seek(e)}
graph.onpointermove=e=>{if(graph.hasPointerCapture(e.pointerId))seek(e)}
document.addEventListener('keydown',e=>{
  if(!current || e.target.matches('select,input,button'))return
  if(e.code==='Space'){e.preventDefault();$('play').click()}
  if(['ArrowLeft','ArrowRight'].includes(e.code)){
    play(false)
    time=T.MathUtils.clamp(time+(e.code==='ArrowLeft'?-1:1)/current.data.summary.fps,0,current.duration)
  }
})
function plot(data,i){
  const ctx=graph.getContext('2d'),w=graph.width,h=graph.height
  ctx.clearRect(0,0,w,h)
  const values=data.curves[$('curve').value]
  const a=Math.min(0,...values),b=Math.max(.001,...values)
  const x=j=>inset+(w-inset-15)*j/(values.length-1)
  ctx.font='21px ui-monospace,monospace'
  ctx.fillStyle='#929eaa'
  const keys=Object.values(data.beats)
  phases.forEach((name,k)=>{
    const l=x(keys[k]),r=x(keys[k+1])
    ctx.fillStyle=k%2?'#22262b':'#1b1e22'
    ctx.fillRect(l,0,r-l-3,h-91)
    ctx.fillStyle='#afb8c1'
    if(r-l>ctx.measureText(name).width+16)ctx.fillText(name,l+10,23)
  })
  ctx.strokeStyle='#ff995b';ctx.lineWidth=3
  ctx.beginPath()
  values.forEach((v,j)=>ctx.lineTo(x(j),h-98-(h-134)*(v-a)/(b-a)))
  ctx.stroke()
  for(const [row,label] of ['Left','Right','Grip'].entries()){
    const y=h-78+row*27
    ctx.fillStyle='#b2bac3';ctx.fillText(label,0,y+16)
    ctx.fillStyle='#30363c';ctx.fillRect(inset,y,w-inset-15,14)
    ctx.fillStyle=row===2?'#ff995b':'#7adcc6'
    for(let j=0;j<values.length-1;j++)if(data.contacts[j]&(1<<row))ctx.fillRect(x(j),y,x(j+1)-x(j)+.4,14)
  }
  ctx.fillStyle='#f1f2ed';ctx.fillRect(x(i)-1,0,3,h-6)
  $('metric').textContent=metrics[$('curve').value](values[i])
}
function tick(now){
  const dt=T.MathUtils.clamp((now-last)/1000,0,.08);last=now
  if(current){
    const {duration,action,mixer,data,root}=current
    if(playing){
      time+=dt*Number($('speed').value)
      if(time>=duration){time=duration;play(false)}
    }
    action.paused=false
    mixer.setTime(time)
    if(reference?.helper.visible){
      const [k,u]=position(data,time)
      const b=Object.values(reference.data.beats)
      reference.action.paused=false
      reference.mixer.setTime(T.MathUtils.lerp(b[k],b[k+1],u)/reference.data.summary.fps)
      reference.model.position.z=root.position.z-reference.root.position.z
      reference.model.updateMatrixWorld(true)
    }
    if(fit){
      const z=root.position.z+.21*data.spec.scale
      camera.position.z+=z-pivotZ;orbit.target.z=z;pivotZ=z
    }
    const i=Math.min(data.contacts.length-1,Math.round(time*data.summary.fps))
    $('stamp').textContent=`${time.toFixed(2)} / ${duration.toFixed(2)}`
    if(i!==lastFrame){
      $('phase').textContent=`${phases[position(data,time)[0]]}  /  ${data.contacts[i]&4?'Gripped':'Free'}`
      $('effort').textContent=metrics.effort(data.curves.effort[i])
      $('margin').textContent=metrics.margin_m(data.curves.margin_m[i])
      $('source').textContent=data.source_frames[i].toFixed(1)
      const [x,y,z]=data.curves.com[i]
      dot.position.set(x,y,z);plumb.position.set(x,0,z);plumb.scale.y=y
      footMark.position.set(x,.005,z)
      dot.material.color.setHex(data.curves.margin_m[i]<0?0xff995b:0x7adcc6)
      plot(data,i);lastFrame=i
    }
    orbit.update()
    renderer.render(scene,camera)
  }
  requestAnimationFrame(tick)
}
switchTo(0)
requestAnimationFrame(tick)
