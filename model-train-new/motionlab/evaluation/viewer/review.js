import * as T from 'three'
const $=id=>document.getElementById(id)
const {cases,library}=JSON.parse($('data').textContent)
const C=['#008477','#cb602f','#5466ba']
const V=(...xyz)=>new T.Vector3(...xyz)
const up=V(0,0,1), rad=Math.PI/180, clamp=T.MathUtils.clamp
const float=s=>new Float32Array(binary(s))
function binary(s){
  const raw=atob(s), a=new Uint8Array(raw.length)
  for(let i=0;i<a.length;i++) a[i]=raw.charCodeAt(i)
  return a.buffer
}
const meshCache=new Map()
function nativeShape(key){
  if(!meshCache.has(key)){
    const [vertices,indices]=library[key], g=new T.BufferGeometry()
    g.setAttribute('position',new T.BufferAttribute(float(vertices),3))
    g.setIndex(new T.BufferAttribute(new Uint32Array(binary(indices)),1))
    g.computeVertexNormals()
    meshCache.set(key,g)
  }
  return meshCache.get(key)
}
function material(color,roughness=.68){
  return new T.MeshStandardMaterial({color,roughness,metalness:.025})
}
function mesh(group,geo,mat){
  const object=new T.Mesh(geo,mat)
  group.add(object)
  return object
}
const ball=new T.SphereGeometry(1,24,16)
function ellipse(group,mat,p,scale){
  const obj=mesh(group,ball,mat)
  obj.position.set(...p)
  obj.scale.set(...scale)
  return obj
}
// Surface profiles run along local Y. All lengths are in metres.
function profile(group,mat,keys){
  const rings=(keys.length-1)*4, n=32, points=[],tri=[]
  const curve=new T.CatmullRomCurve3(keys.map(([y,x,z])=>V(y,x,z)),false,'catmullrom',.42)
  const offset=new T.CatmullRomCurve3(keys.map(([y,x,z,c=0])=>V(c,0,0)),false,'catmullrom',.42)
  for(let k=0;k<=rings;k++){
    const p=curve.getPoint(k/rings), cx=offset.getPoint(k/rings).x
    for(let j=0;j<n;j++){
      const a=2*Math.PI*j/n
      points.push(cx+p.y*Math.cos(a),p.x,p.z*Math.sin(a))
      if(k<rings){
        const i=k*n+j,b=k*n+(j+1)%n
        tri.push(i,i+n,b,b,i+n,b+n)
      }
    }
  }
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.Float32BufferAttribute(points,3))
  g.setIndex(tri)
  g.computeVertexNormals()
  return mesh(group,g,mat)
}
const axis=(part,x=1,y=0,z=0)=>V(x,y,z).applyQuaternion(part.quaternion)
const point=(part,...v)=>axis(part,...v).add(part.position)
const mid=(a,b,t=.5)=>a.clone().lerp(b,t)
function align(node,start,finish,front,base=1){
  const y=finish.clone().sub(start), len=y.length()
  y.normalize()
  const z=front.clone().cross(y).normalize(), x=y.clone().cross(z)
  node.position.copy(start)
  node.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(x,y,z))
  node.scale.y=len/base
}
const cloth=material('#2b3f56'),joint=material('#b8c7cd'), limb=material('#d4e0e2')
const headMat=material('#e3e9e9'),face=material('#263e51',.36),sole=material('#30485a')
const bone=material('#cbbda6'),spine=material('#d98845')
function mannequin(group,r,paint){
  // The fitted surface is display-only. No dimensions feed back into the model.
  const attached=name=>{const a=new T.Group();group.add(a);bindings.push([a,r[name]]);return a}
  const free=()=>{const o=new T.Group();group.add(o);return o}
  const bindings=[],motions=[]
  const head=attached('head')
  profile(head,headMat,[[-.057,.002,.004,.043],[-.05,.043,.042,.037],
    [-.018,.067,.065,.014],[.033,.088,.078,-.002],[.083,.093,.081,-.005],
    [.124,.082,.073,-.006],[.15,.051,.049,-.007],[.162,.002,.002,-.006]])
  // Brow, ears and nose disambiguate facing direction from every azimuth.
  ellipse(head,face,[.049,.037,0],[.046,.026,.065])
  ellipse(head,headMat,[.084,.006,0],[.010,.013,.012])
  for(const sign of [-1,1]){
    ellipse(head,joint,[-.003,.026,sign*.077],[.016,.026,.009])
    ellipse(head,paint,[-.003,.026,sign*.084],[.008,.013,.003])
  }
  const neck=free(),chest=free(),waist=free(),pelvis=free()
  profile(neck,limb,[[-.025,.050,.051],[.045,.062,.052],[.125,.054,.052]])
  profile(chest,paint,[[-.012,.078,.108],[.035,.093,.122],[.109,.111,.146],[.187,.122,.169,.006],[.245,.119,.18,.007],[.289,.112,.18],[.317,.092,.163],[.342,.078,.126],[.355,.069,.069]])
  profile(waist,paint,[[.054,.073,.105],[.118,.094,.123],[.17,.092,.119],[.208,.087,.116],[.244,.079,.108]])
  profile(pelvis,cloth,[[-.087,.034,.077],[-.05,.088,.142,-.014],[.009,.111,.162,-.016],[.072,.108,.148,-.008],[.124,.097,.134],[.135,.09,.125]])
  profile(pelvis,paint,[[.106,.103,.142],[.119,.1,.139]])
  const hip=()=>mid(r.femur_l.position,r.femur_r.position)
  motions.push(()=>{
    const top=point(r.thorax,-.023,.025), base=point(r.lumbar1,.060,0)
    const h=hip(), low=point(r.lumbar5,.075,0)
    align(neck,top,point(r.head,.0,.036),axis(r.head),.125)
    align(chest,base,top,axis(r.thorax),.329)
    align(waist,h,base,axis(r.lumbar3),.201)
    align(pelvis,h,low,axis(r.pelvis),.131)
  })
  for(const side of ['r','l']){
    const select=name=>r[name+'_'+side], pos=name=>select(name).position
    const thigh=free(),shin=free(),upper=free(),fore=free(),shoe=free()
    const shoulder=attached('humerus_'+side),wrist=attached('lunate_'+side)
    const knee=attached('tibia_'+side), elbow=attached('ulna_'+side)
    ellipse(shoulder,paint,[0,-.014,0],[.066,.08,.065])
    profile(upper,limb,[[-.313,.02,.025],[-.285,.039,.035],[-.214,.045,.041,-.002],[-.152,.055,.045],[ -.095,.054,.05],[0,.049,.042]])
    profile(upper,paint,[[-.115,.057,.052],[-.063,.066,.064],[0,.062,.061],[.034,.049,.051]])
    ellipse(elbow,joint,[0,0,0],[.04,.038,.04])
    profile(fore,limb,[[-.268,.024,.03],[-.227,.027,.031],[-.153,.034,.034],[ -.085,.045,.042],[ -.043,.047,.041],[0,.031,.032]])
    profile(fore,cloth,[[-.253,.029,.035],[-.23,.032,.036]])
    ellipse(wrist,limb,[0,-.034,0],[.042,.055,.024])
    const thumb=select('distal_thumb')
    for(const id of ['thumb','2','3','4','5']){
      const a=id==='thumb'?select('firstmc'):select(id+'proxph')
      const b=id==='thumb'?thumb:select(id+'distph')
      const finger=ellipse(group,limb,[0,0,0],[.011,.05,.011])
      motions.push(()=>{
        const ab=b.position.clone().sub(a.position)
        finger.position.copy(mid(a.position,b.position))
        finger.scale.y=ab.length()/2+.014
        finger.quaternion.setFromUnitVectors(V(0,1,0),ab.normalize())
      })
    }
    profile(thigh,limb,[[-.433,.025,.03],[-.402,.055,.055],[-.365,.059,.053],
      [-.29,.075,.062,.004],[-.216,.088,.071,.005],[-.116,.088,.081],[-.02,.07,.074]])
    profile(thigh,cloth,[[-.26,.082,.067,.006],[-.255,.088,.074,.006],[-.186,.099,.081,.002],[-.086,.102,.086,-.007],
      [-.025,.096,.089,-.008],[.047,.077,.078,-.008],[.076,.039,.063,-.015],[.088,.001,.001,-.018]])
    profile(thigh,paint,[[-.249,.0895,.075,.006],[-.237,.092,.077,.006]])
    ellipse(knee,joint,[.008,-.001,0],[.056,.056,.056])
    ellipse(attached('patella_'+side),limb,[0,0,0],[.027,.041,.038])
    profile(shin,limb,[[-.409,.032,.031],[-.346,.031,.032],[-.27,.041,.038,-.006],
      [-.172,.057,.049,-.014],[-.111,.064,.055,-.013],[-.065,.053,.05,-.005],[0,.046,.047]])
    profile(shin,cloth,[[-.411,.034,.036],[-.346,.034,.034],[-.309,.04,.037,-.004]])
    profile(shoe,sole,[[0,.109,.041],[.004,.124,.05],[.016,.128,.051],[.023,.124,.049]])
    profile(shoe,limb,[[.019,.125,.049],[.038,.119,.049],[.05,.097,.047,-.018],[.074,.063,.043,-.045],[.094,.04,.035,-.05]])
    motions.push(()=>{
      for(const [node,end,start,n,base] of [[thigh,'tibia','femur','femur',.406],
          [shin,'talus','tibia','tibia',.400],[upper,'ulna','humerus','humerus',.293],
          [fore,'lunate','ulna','radius',.260]]){
        // Reverse the segment basis while keeping the local Y along the bone.
        const a=pos(start),b=pos(end)
        align(node,a,a.clone().multiplyScalar(2).sub(b),axis(select(n)),base)
      }
      const heel=pos('calcn'), dir=pos('toes').clone().sub(heel)
      dir.z=0
      dir.normalize()
      shoe.position.copy(heel).addScaledVector(dir,.1)
      shoe.position.z=heel.z-.0198
      shoe.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(dir,up,dir.clone().cross(up)))
    })
  }
  return ()=>{
    for(const [target,obj] of bindings){
      target.position.copy(obj.position)
      target.quaternion.copy(obj.quaternion)
    }
    for(const fn of motions)fn()
  }
}

function studio(scene,roots){
  scene.add(new T.HemisphereLight(0xe5f2ff,0xecdace,1.85))
  for(const [x,y,z,c,i] of [[3,-4,5,0xfffcf4,2.35],[-3,3,4,0xc4e8ff,1.68],[1,4,1,0xffffff,.66]]){
    const lamp=new T.DirectionalLight(c,i)
    lamp.position.set(x,y,z)
    scene.add(lamp)
  }
  const grid=new T.GridHelper(2.4,24,0x95a9b8,0xbac7ce)
  grid.rotation.x=Math.PI/2
  grid.material.transparent=true; grid.material.opacity=.32
  scene.add(grid)
  const c=document.createElement('canvas')
  c.width=c.height=128
  const ctx=c.getContext('2d'),g=ctx.createRadialGradient(64,64,1,64,64,64)
  g.addColorStop(0,'#213949');g.addColorStop(.46,'#21394986');g.addColorStop(1,'#21394900')
  ctx.fillStyle=g;ctx.fillRect(0,0,128,128)
  const map=new T.CanvasTexture(c)
  function shadow(w,h,a){
    return mesh(scene,new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({transparent:true,opacity:a,map,depthWrite:false}))
  }
  const pool=shadow(1.22,.96,.16)
  pool.position.z=.001
  for(const side of ['r','l']){
    const heel=roots['calcn_'+side].position, toe=roots['toes_'+side].position
    const p=shadow(.47,.21,.52)
    p.position.copy(mid(heel,toe))
    p.position.z=.002
    p.rotation.z=Math.atan2(toe.y-heel.y,toe.x-heel.x)
  }
}
function subject(c,index){
  const paint=material(C[index%C.length]),poses=float(c.poses)
  const nodes=c.bodies.map(()=>new T.Object3D()),n=nodes.length
  const r=Object.fromEntries(nodes.map((node,i)=>[c.bodies[i],node]))
  const scene=new T.Scene(), skin=new T.Group(), bones=new T.Group()
  scene.add(skin,bones);bones.add(...nodes)
  for(const [id,key,x,y,z,w,i,j,k] of c.bones){
    const name=c.bodies[id]
    const mat=name.startsWith('lumbar')?spine:/^(femur|patella|tibia|talus|pelvis)/.test(name)?paint:bone
    const o=mesh(nodes[id],nativeShape(key),mat)
    o.position.set(x,y,z)
    o.quaternion.set(i,j,k,w)
  }
  const dress=mannequin(skin,r,paint)
  function update(t,layer){
    for(let i=0;i<n;i++){
      const offset=(t*n+i)*7
      nodes[i].position.fromArray(poses,offset)
      nodes[i].quaternion.fromArray(poses,offset+3).normalize()
    }
    bones.visible=layer==='bone'
    skin.visible=!bones.visible
    if(skin.visible) dress()
  }
  update(0,'skin')
  studio(scene,r)
  const panel=document.createElement('article')
  panel.style.setProperty('--paint',C[index%C.length])
  panel.innerHTML='<div class="top"><div class="row"><span class="code"></span><h2></h2></div>'+
    '<div class="details"></div><small class="muted"></small></div>'+
    '<div class="stats">'+['重心下降','膝屈曲','腰段变化'].map((s,i)=>
     '<div><small>'+s+'</small><span class="reading '+(!i?'em':'')+'"></span></div>').join('')+'</div>'
  panel.querySelector('.code').textContent=c.id
  panel.querySelector('h2').textContent=c.label
  panel.querySelector('.details').textContent='跟距 '+c.width+' mm　脚尖外开 '+c.toe+'°'
  panel.querySelector('.muted').textContent=c.shape.map((s,k)=>['股骨','胫骨','腰段'][k]+' '+(+((s*100).toFixed(1)))+'%').join('  ·  ')
  panel.querySelector('.top').onclick=()=>focus(only===index&&synchronized?-1:index)
  const readings=panel.querySelectorAll('.reading')
  function draw(t,layer){
    update(t,layer)
    readings[0].textContent=Math.round(c.metrics[0][t])+' mm'
    readings[1].textContent=c.metrics[1][t].toFixed(1)+'°'
    readings[2].textContent=Math.abs(c.metrics[4][t]).toFixed(1)+'°'
  }
  return {scene,draw,panel}
}
const movie=new URLSearchParams(location.search).has('movie')
document.body.classList.toggle('movie',movie)
let renderer
try{
  renderer=new T.WebGLRenderer({canvas:$('surface'),antialias:true,alpha:true,preserveDrawingBuffer:true})
}catch(err){$('error').hidden=false;throw err}
renderer.setPixelRatio(Math.min(2,devicePixelRatio))
renderer.setClearColor(0xffffff,0)
const camera=new T.OrthographicCamera(-1,1,1,-1,.1,20)
camera.up.copy(up)
const rigs=cases.map(subject)
const stage=$('stage'),seek=$('seek'),select=$('focus')
// Never retime clips for display. Different clocks get their own scrubbers.
const synchronized=cases.length>1&&cases.length<=3&&cases.every(c=>
  c.metrics[0].length===cases[0].metrics[0].length&&c.finish===cases[0].finish&&
  c.bottom.every((t,i)=>t===cases[0].bottom[i]))
let last=cases[0].metrics[0].length-1, [low,high]=cases[0].bottom, finish=cases[0].finish
seek.max=last
const compact=()=>window.innerWidth<=740
const chooseAll=new Option('全部对照','-1')
if(synchronized)select.add(chooseAll)
cases.forEach((s,i)=>select.add(new Option(s.id+' '+s.label,i)))
let current=low, angle=42, elevation=7, zoom=1, layer='skin', only=-1, shown=[]
let running=false, started=0, origin=0, velocity=1
function focus(i){
  only=i<0&&(compact()||!synchronized)?0:i
  if(!synchronized){
    const c=cases[only]
    last=c.metrics[0].length-1
    low=c.bottom[0];high=c.bottom[1];finish=c.finish
    seek.max=last
    current=running?0:low
    origin=current;started=performance.now()
  }
  shown=only<0?rigs:[rigs[only]]
  select.value=String(only)
  $('panels').replaceChildren(...shown.map(x=>x.panel))
  resize()
}
function resize(){
  chooseAll.disabled=compact()
  if(compact()&&only<0)return focus(0)
  renderer.setSize(stage.clientWidth,stage.clientHeight,false)
  draw()
}
function draw(){
  const t=current,h=stage.clientHeight,w=stage.clientWidth/shown.length
  const top=shown[0].panel.querySelector('.top').getBoundingClientRect().height
  const base=h-shown[0].panel.querySelector('.stats').offsetTop
  const height=Math.max(1.89*h/Math.max(60,h-top-base),1.39*h/w)/zoom
  const center=V(.09*Math.cos(angle*rad)**2,0,.815)
  if(elevation>72)center.z=.58
  camera.position.copy(center).addScaledVector(V(Math.sin(angle*rad)*Math.cos(elevation*rad),
    -Math.cos(angle*rad)*Math.cos(elevation*rad),Math.sin(elevation*rad)),4)
  camera.lookAt(center)
  const shift=(top-base)*.5*height/h
  camera.top=height*.5+shift;camera.bottom=-height*.5+shift
  camera.right=.5*height*w/h;camera.left=-camera.right
  camera.updateProjectionMatrix()
  renderer.setScissorTest(true)
  shown.forEach(({draw,scene},i)=>{
    draw(t,layer)
    const x=Math.round(i*w),width=Math.round((i+1)*w)-x
    renderer.setViewport(x,0,width,h)
    renderer.setScissor(x,0,width,h)
    renderer.render(scene,camera)
  })
  renderer.setScissorTest(false)
  $('time').textContent=(t/100).toFixed(2)+' / '+(last/100).toFixed(2)+' s'
  $('phase').textContent=!t?'站立':t<low?'下蹲':t<=high?'蹲底':t<finish?'起身':'回站'
  seek.value=t
  seek.style.setProperty('--played',(100*t/last)+'%')
}
function controls(){
  for(const b of document.querySelectorAll('[data-angle]')){
    const hit=b.dataset.angle==='top'?elevation>80:(Number(b.dataset.angle)===angle&&elevation<=80)
    b.setAttribute('aria-pressed',String(hit))
  }
  for(const b of document.querySelectorAll('[data-layer]'))b.setAttribute('aria-pressed',String(b.dataset.layer===layer))
  $('play').setAttribute('aria-label',running?'暂停':'播放')
  $('play').innerHTML='<svg viewBox="0 0 20 20"><path fill="currentColor" d="'+(running?'M4 3h4v14H4zm8 0h4v14h-4z':'M5 2l13 8-13 8z')+'"/></svg>'
}
function stop(){running=false;controls()}
function jump(t){stop();current=clamp(Math.round(t),0,last);draw()}
function play(reset=false){
  if(running)return stop()
  if(reset||current===last)current=0
  running=true
  origin=current;started=performance.now()
  controls()
}
function tick(now){
  if(running&&!document.hidden){
    const frame=Math.floor((origin+(now-started)*velocity*.1)%(last+1))
    if(frame!==current&&frame>=0){current=frame;draw()}
  }
  requestAnimationFrame(tick)
}
function setCamera(a){
  angle=a==='top'?90:Number(a)
  elevation=a==='top'?89.95:angle===42?7:2
  zoom=1;controls();draw()
}
for(const b of document.querySelectorAll('[data-angle]'))b.onclick=()=>setCamera(b.dataset.angle)
for(const b of document.querySelectorAll('[data-layer]'))b.onclick=()=>{layer=b.dataset.layer;controls();draw()}
select.onchange=()=>focus(+select.value)
$('play').onclick=()=>play()
$('bottom').onclick=()=>jump(low)
$('start').onclick=()=>jump(0)
$('rate').onchange=e=>{
  velocity=+e.target.value
  started=performance.now()
  origin=current
}
seek.oninput=()=>jump(+seek.value)
window.addEventListener('keydown',e=>{
  if(e.target.tagName==='SELECT')return
  if(e.code==='Space'){e.preventDefault();play()}
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();jump(current+(e.key==='ArrowLeft'?-1:1))}
})
let drag=null
stage.onpointerdown=e=>{
  if(e.target.closest('.top'))return
  stage.setPointerCapture(e.pointerId)
  drag=[e.clientX,e.clientY,angle,elevation]
}
stage.onpointermove=e=>{
  if(!drag)return
  angle=drag[2]-(e.clientX-drag[0])*.43
  elevation=clamp(drag[3]+(e.clientY-drag[1])*.33,0,89.95)
  controls();draw()
}
stage.onpointerup=stage.onpointercancel=()=>{drag=null}
stage.onwheel=e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-.001*e.deltaY),.72,2.8);draw()}
new ResizeObserver(resize).observe(stage)
focus(-1)
controls()
if(movie){
  window.showFrame=(t,a,style,caption)=>{
    layer=style;current=t;$('viewName').textContent=caption;setCamera(a)
  }
}else if(!matchMedia('(prefers-reduced-motion: reduce)').matches)play(true)
requestAnimationFrame(tick)
window.reviewReady=true
