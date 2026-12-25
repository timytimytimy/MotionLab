import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Scene} from 'three'
import {parseGLB,createSkeleton} from '../src/human/skeleton.js'
import {anatomy} from '../src/render/anatomy.js'
import {buildTendonMask} from '../src/render/tendons.js'
import profiles from '../assets/tendon-profiles.json' with {type:'json'}
import meta from '../assets/human-muscle-rig.json' with {type:'json'}

const data=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
const asset=parseGLB(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength))
const scene=new Scene()
const layers=anatomy(scene,asset,createSkeleton(asset))
const mesh=scene.children.find(m=>m.material?.bumpMap&&!m.material.transparent)
const {palette,position,color}=mesh.geometry.attributes
const mask=buildTendonMask(mesh.geometry,meta)
const cells=new Map(meta.structures.filter(s=>s.layer==='muscles').map(s=>[s.cell,{...s,indices:[]}]))
for(let i=0;i<position.count;i++)cells.get(Math.floor(palette.getX(i)*512))?.indices.push(i)

test('逐侧检查肌腱和肌腹，直接肌性附着保持肌腹色',()=>{
  assert.equal(cells.size,206)
  for(const {base,id,indices} of cells.values()){
    const {start,end}=profiles[base]
    if(start[0]==='direct'&&end[0]==='direct')assert.ok(indices.every(i=>mask[i]===0),id)
    else assert.ok(indices.some(i=>mask[i]>100),id)
    assert.ok(indices.some(i=>mask[i]===0),id)
    if(base.startsWith('triceps_')){
      assert.ok(indices.some(i=>position.getY(i)<1.07&&mask[i]>(base==='triceps_medial'?145:205)),id+' elbow')
      assert.equal(indices.some(i=>position.getY(i)>1.23&&mask[i]>150),base==='triceps_long',id+' upper')
      assert.ok(indices.some(i=>Math.abs(position.getY(i)-1.15)<.025&&mask[i]===0),id+' belly')
    }
    if(base==='pectoralis_major_sternocostal'){
      assert.ok(indices.some(i=>Math.abs(position.getX(i))<.025&&mask[i]>210),id+' sternum')
      assert.ok(indices.some(i=>Math.abs(position.getX(i))>.15&&mask[i]>210),id+' insertion')
    }
  }
})
test('完整、局部和单看保留肌腱色，张力只影响肌腹，关闭后可逆',()=>{
  const name='triceps_long'
  const {indices}=Array.from(cells.values()).find(s=>s.base===name)
  const tip=indices.find(i=>mask[i]===255)
  const belly=indices.find(i=>mask[i]===0)
  const render=tint=>layers.animate({highlights:{},tensionColors:{[name]:tint}})
  const rgb=i=>Array.from(color.array.subarray(3*i,3*i+3))
  for(const [study,visible] of [[null,null],[null,new Set([name])],[[name],null]]){
    const paint=tendons=>layers('tension',[],study,null,visible,{tendons})
    paint(true)
    render(0xff0000)
    const ivory=rgb(tip),red=rgb(belly)
    assert.ok(ivory[1]>.65&&red[1]===0)
    render(0x0000ff)
    assert.deepEqual(rgb(tip),ivory)
    assert.notDeepEqual(rgb(belly),red)
    paint(false)
    render(0xff0000)
    assert.equal(rgb(tip)[1],0)
    assert.deepEqual(rgb(belly),red)
    paint(true)
    render(0xff0000)
    assert.deepEqual(rgb(tip),ivory)
  }
  layers('bones',[])
  assert.equal(mesh.visible,false)
})

import {inspectTendons} from '../src/render/tendon-links.js'
import {bindPose} from '../src/render/binding.js'
import {Vector3} from 'three'
import elbow from '../src/motions/elbow-demo/index.js'
import bench from '../src/motions/bench/index.js'

test('六类附着配置覆盖全部肌群，缺失路径有显式标记',()=>{
  const kinds=new Set(),structures=new Set(meta.structures.map(s=>s.base))
  assert.equal(Object.keys(profiles).length,103)
  for(const {base,attachments} of cells.values()){
    const {start,end,proxy,via}=profiles[base]
    assert.equal(!!proxy,!attachments?.length,base)
    for(const [kind,...names] of [start,end]){
      kinds.add(kind)
      assert.ok(names.length)
      for(const name of names)assert.ok(structures.has(name)||['hyoid','palmar_aponeurosis'].includes(name),name)
    }
    if(via)assert.ok(structures.has(via))
  }
  assert.deepEqual([...kinds].sort(),['common','cord','direct','fan','sheet','short'])
})
test('切换连接时隐藏无关网格，深层目标不受浅层连接遮挡',()=>{
  const links=scene.getObjectByName('tendon-links')
  const active=()=>inspectTendons(links).filter(p=>p.visible).map(p=>p.id)
  layers('tension',[],null,null) // explicitly opaque, including every connector
  assert.equal(active().length,16)
  layers('tension',[],['triceps_long'],null,null,{bridges:'only'})
  assert.ok(links.visible&&!mesh.visible)
  assert.deepEqual(active(),['triceps_sheet','triceps_sheet'])
  layers('tension',[],['triceps_medial'],null,null,{bridges:'only'})
  assert.ok(mesh.visible&&!links.visible)
  layers('tension',[],null,{opacity:.3,bases:new Set(profilesForChest()),selected:new Set(['pectoralis_minor'])})
  assert.ok(!active().includes('pectoral_fan'))
  function profilesForChest(){return Object.keys(profiles).filter(n=>n.startsWith('pectoralis_major'))}
  for(const options of [{tendons:false},{bridges:'off'},{bridges:false}]){
    layers('tension',[],null,null,null,options)
    assert.ok(!links.visible&&mesh.visible)
  }
  layers('bones',[])
  assert.ok(!links.visible&&!mesh.visible)
})
test('卧推及屈肘切换时两侧轨道跟随原网格，单看连接仍动态更新',()=>{
  const rig=createSkeleton(asset),local=new Scene(),apply=bindPose(rig)
  const paint=anatomy(local,asset,rig)
  const links=local.getObjectByName('tendon-links')
  const {position}=links.geometry.attributes
  const n=links.userData.ringSize
  const p=new Vector3(),target=new Vector3()
  let initial,moved=false
  for(const motion of [elbow,bench]){
    const model=motion.createModel(),params=motion.makePreset(motion.initial)
    for(const t of [0,.25,.51,.8,1]){
      const frame=model.solve(params,t)
      apply(frame)
      paint('tension',[],null,null,null,{bridges:t===0?'on':'only'})
      paint.animate(frame)
      if(!initial)initial=position.array.slice()
      else if(!moved)moved=initial.some((f,i)=>Math.abs(f-position.array[i])>.001)
      for(const part of inspectTendons(links)){
        for(const [j,{a,b}] of part.rows.entries()){
          for(const [pin,k] of [[a,n/2],[b,0]]){
            p.fromBufferAttribute(position,part.first+j*n*part.steps+k)
            pin.mesh.getVertexPosition(pin.index,target)
            assert.ok(p.distanceTo(target)<1e-6,part.id)
          }
        }
      }
      assert.ok(position.array.every(Number.isFinite)&&links.geometry.attributes.normal.array.every(Number.isFinite))
    }
  }
  assert.ok(moved)
})

test('解剖原色独立于张力和焦点，差异模式保留冷灰和蓝色',()=>{
  const name='triceps_long'
  const index=Array.from(cells.values()).find(s=>s.base===name).indices.find(i=>mask[i]===0)
  layers('tension',[],null,null)
  function paint(muscleView,tensionColors,focusMuscles=[]){
    layers.animate({highlights:{},muscleView,tensionColors,focusMuscles})
    return Array.from(color.array.subarray(3*index,3*index+3))
  }
  const natural=paint('atlas',{})
  assert.ok(natural[0]>natural[1]&&natural[1]>natural[2])
  assert.deepEqual(paint('atlas',{[name]:0x0000ff},[name]),natural)
  assert.equal(paint('difference',{[name]:0x0000ff})[0],0)
  const neutral=paint('difference',{})
  assert.ok(neutral[0]<neutral[2])
  assert.deepEqual(paint('missing',{}),neutral)
  assert.deepEqual(paint('heat',{}),natural)
  assert.notDeepEqual(natural,neutral)
  assert.equal(paint('heat',{[name]:0xff0000})[2],0)
})

test('肌腹色、凹凸与粗糙度贴图分开，腹壁示意随图层切换',()=>{
  const {map,bumpMap,roughnessMap}=mesh.material
  assert.notEqual(map,bumpMap)
  assert.equal(roughnessMap,bumpMap)
  const edge=mesh.geometry.attributes.attachment.array
  layers('tension',[],null,null)
  const rectus=Array.from(cells.values()).find(s=>s.base==='rectus_abdominis')
  const index=rectus.indices.find(i=>edge[i]>190&&mask[i]===0)
  assert.ok(index!==undefined)
  layers('tension',[],null,null,new Set([rectus.base]))
  assert.equal(edge[index],0)
  layers('tension',[],null,null,null,{tendons:false})
  assert.ok(edge.every(v=>v===0))
})
