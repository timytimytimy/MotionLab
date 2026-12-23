import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Scene,Mesh,Raycaster,Vector3} from 'three'
import {surfaceLayer} from '../src/motions/bench/surface.js'
import {anatomy} from '../src/render/anatomy.js'
import {parseGLB,createSkeleton} from '../src/human/skeleton.js'
import {blendSurface} from '../src/render/canvas.js'
import meta from '../assets/human-muscle-rig.json' with {type:'json'}

test('自动淡化局部遮挡，手动调节时保留所选肌群',()=>{
  const chest=surfaceLayer(['pectoralis_minor'])
  assert.equal(chest.opacity,.32)
  assert.ok(chest.bases.has('pectoralis_major_clavicular')&&chest.bases.has('pectoralis_major_sternocostal'))
  assert.ok(!chest.bases.has('pectoralis_minor')&&!chest.bases.has('trapezius_upper'))
  assert.ok(surfaceLayer(['rhomboids']).bases.has('trapezius_middle'))
  const initial=surfaceLayer(['pectoralis_major_clavicular'])
  assert.equal(initial.opacity,.5)
  assert.ok(initial.bases.has('deltoid_anterior'))
  assert.ok(!initial.bases.has('pectoralis_major_clavicular'))
  assert.deepEqual(initial,surfaceLayer(['pectoralis_major_clavicular'],.5))
  const manual=surfaceLayer(['triceps_long','triceps_medial','triceps_lateral'],.4)
  assert.ok(manual.bases.has('latissimus_dorsi'))
  assert.ok(!manual.bases.has('triceps_long')&&!manual.bases.has('triceps_lateral'))
  assert.equal(manual.opacity,.4)
})
test('真实肌肉网格分层后没有丢失或重复三角面，单看与原始图层可恢复',()=>{
  const data=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
  const asset=parseGLB(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength))
  const scene=new Scene()
  const layers=anatomy(scene,asset,createSkeleton(asset))
  const mesh=scene.children.find(m=>m.material?.bumpMap&&!m.material.transparent)
  const overlay=scene.children.find(m=>m.material?.userData.surface)
  const mask=scene.children.find(m=>m.material?.colorWrite===false)
  const idx=mesh.geometry.index
  const names=Object.fromEntries(meta.structures.map(s=>[s.cell,s.base]))
  for(const p of meta.patches)names[p.cell]=p.covering.replace(/_[lr]$/,'')
  const target=['pectoralis_minor'],surface=surfaceLayer(target)
  layers('tension',[],null,surface)
  assert.equal(overlay.skeleton,mesh.skeleton)
  assert.equal(overlay.geometry.attributes.color,mesh.geometry.attributes.color)
  assert.ok(overlay.visible&&mask.visible)
  assert.equal(overlay.material.opacity,.32)
  let front=0,deep=0,minor=0
  const uv=mesh.geometry.attributes.palette
  for(let i=0;i<idx.count;i+=3){
    const base=names[Math.floor(uv.getX(idx.array[i])*512)]
    if(base==='pectoralis_minor')minor+=3
    const outer=surface.bases.has(base)
    const split=outer?overlay.geometry.index:mesh.geometry.index
    for(let j=0;j<3;j++)assert.equal(split.array[outer?front++:deep++],idx.array[i+j])
  }
  assert.ok(front>0&&minor>0)
  assert.equal(overlay.geometry.drawRange.count,front)
  assert.equal(mesh.geometry.drawRange.count,deep)
  layers('tension',[],target)
  assert.equal(mesh.geometry.drawRange.count,minor)
  assert.ok(!overlay.visible&&!mask.visible)
  layers('tension',[],null,surfaceLayer(target,0))
  assert.ok(!overlay.visible&&mesh.geometry.drawRange.count<idx.count)
  layers('tension',[],null,surfaceLayer(target,1))
  assert.ok(!overlay.visible&&mesh.geometry.index===idx)
  layers('bones',[],null)
  assert.ok(!overlay.visible&&!mesh.visible)
})
test('软件渲染透明合成保留底色及透明背景',()=>{
  assert.equal(blendSurface(0xff000000,0xffffffff,.5),0xff808080)
  assert.equal(blendSurface(0,0xff2288ff,.5),0x802288ff)
  assert.equal(blendSurface(0xff123456,0xffffffff,0),0xff123456)
})

test('完整与局部按相同张力着色，局部筛选与表层淡化可同时使用',async()=>{
  const {categories,groupFor}=await import('../src/motions/bench/muscles.js')
  const {cellRegion}=await import('../src/motions/bench/tension.js')
  const {colorsFor}=await import('../src/motions/bench/heat-panel.js')
  const {default:bench}=await import('../src/motions/bench/index.js')
  const {sample}=await import('../src/motions/bench/tension.js')
  const model=bench.createModel(),p=bench.makePreset('optimal')
  const frame=model.solve(p,.78,{massKg:40})
  const input=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
  const asset=parseGLB(input.buffer.slice(input.byteOffset,input.byteOffset+input.byteLength))
  const scene=new Scene()
  const layers=anatomy(scene,asset,createSkeleton(asset),{groupFor,categories})
  const mesh=scene.children.find(m=>m.material?.bumpMap&&!m.material.transparent)
  const overlay=scene.children.find(m=>m.material?.userData.surface)
  const attrs=mesh.geometry.attributes
  const cell=meta.structures.find(s=>s.base==='pectoralis_minor').cell
  const i=attrs.palette.array.findIndex((v,j)=>j%2===0&&Math.floor(v*512)===cell)/2
  assert.ok(i>=0)
  const color=()=>Array.from(attrs.color.array.slice(i*3,i*3+3))
  const names=Object.keys(cellRegion)
  for(const name of names)assert.ok(groupFor(name)>=0,name)
  assert.equal(groupFor('pectoralis_minor'),2)
  const surface=surfaceLayer(['pectoralis_minor'])
  frame.tensionColors=colorsFor(sample(p,frame,40))
  layers('tension',[0,2],null,surface)
  layers.animate(frame)
  const full=color(),count=mesh.geometry.drawRange.count
  const visible=new Set(names.filter(n=>[0,2].includes(groupFor(n))))
  layers('tension',[0,2],null,surface,visible)
  layers.animate(frame)
  assert.deepEqual(color(),full)
  assert.ok(overlay.visible&&mesh.geometry.drawRange.count<count)
  const idx=mesh.geometry.index.array.slice(0,mesh.geometry.drawRange.count)
  assert.ok(idx.includes(i))
  const groups=new Set(meta.structures.filter(s=>visible.has(s.base)).map(s=>s.cell))
  for(const patch of meta.patches)if(visible.has(patch.covering.replace(/_[rl]$/,'')))groups.add(patch.cell)
  for(let j=0;j<idx.length;j+=3)assert.ok(groups.has(Math.floor(attrs.palette.getX(idx[j])*512)))
  frame.tensionColors=colorsFor(sample(p,frame,16))
  layers.animate(frame)
  assert.notDeepEqual(color(),full)
  frame.tensionColors={}
  layers.animate(frame)
  assert.notDeepEqual(color(),full)
})

test('完整视图仅恢复原模型的七类结缔组织，张力、局部和单看保持独立',()=>{
  const data=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
  const asset=parseGLB(data.buffer.slice(data.byteOffset,data.byteOffset+data.length))
  const scene=new Scene(), rig=createSkeleton(asset)
  const layers=anatomy(scene,asset,rig)
  const tissues=meta.structures.filter(s=>s.layer==='connective')
  const ids=new Map(tissues.map(s=>[s.cell,s.id]))
  for(const patch of meta.patches)ids.set(patch.cell,patch.covering)
  const tissue=scene.children.find(m=>m.isMesh&&ids.has(Math.floor(m.geometry.attributes.palette.getX(0)*512)))
  const g=tissue.geometry,original=g.index
  assert.equal(tissue.skeleton,rig.skeleton)
  layers('tension',[])
  assert.ok(tissue.visible)
  const filtered=g.index
  const count=new Map()
  for(let i=0;i<filtered.count;i++){
    const key=ids.get(Math.floor(g.attributes.palette.getX(filtered.getX(i))*512))
    count.set(key,(count.get(key)??0)+1)
  }
  assert.equal(count.size,13)
  // Compare to the actual GLB, including both extra thoracolumbar patches.
  const expected=original.array.filter(i=>ids.get(Math.floor(g.attributes.palette.getX(i)*512))!=='larynx')
  assert.deepEqual(filtered.array,expected)
  assert.deepEqual([...count.keys()].sort(),tissues.filter(s=>s.base!=='larynx').map(s=>s.id).sort())
  const tint=g.attributes.color.array.slice()
  layers.animate({highlights:{l:{},r:{}},tensionColors:{calcaneal_tendon:0xff0000}})
  assert.deepEqual(g.attributes.color.array,tint)
  for(const args of [
    ['tension',[],null,null,null,{connective:false}],
    ['tension',[],['pectoralis_minor']],
    ['tension',[],null,null,new Set(['triceps_long'])],
    ['focus',[]],['bones',[]]
  ]){
    layers(...args)
    assert.equal(tissue.visible,false)
  }
  layers('muscles',[])
  assert.equal(g.index,original)
  layers('tension',[],null,surfaceLayer(['pectoralis_minor']))
  assert.ok(tissue.visible)
  assert.equal(g.index,filtered)
})

test('头部外观跟随头骨，完整与局部仅替换颅骨及下颌，关闭或切到骨骼可还原',()=>{
  const data=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
  const asset=parseGLB(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength))
  const scene=new Scene(),rig=createSkeleton(asset)
  const layers=anatomy(scene,asset,rig)
  const head=scene.getObjectByName('mannequin-head')
  assert.equal(head.parent,rig.bones.head)
  assert.ok(head.geometry.attributes.position.array.every(Number.isFinite))
  const names=Object.fromEntries(meta.structures.map(s=>[s.cell,s.base]))
  const boneMesh=scene.children.find(m=>m.geometry?.attributes.palette?.array.some(
    (v,i)=>i%2===0&&names[Math.floor(v*512)]==='skull'))
  const g=boneMesh.geometry,whole=g.index
  const retained=whole.array.filter(i=>{
    const name=names[Math.floor(g.attributes.palette.getX(i)*512)]
    return name!=='skull' && name!=='mandible'
  })
  assert.ok(retained.length>0 && retained.length<whole.count)
  layers('tension',[],null,surfaceLayer(['pectoralis_minor']))
  assert.ok(head.visible && !head.material.transparent)
  assert.deepEqual(g.index.array,retained)
  const covered=g.index
  layers('bones',[])
  assert.equal(head.visible,false)
  assert.equal(g.index,whole)
  const local=new Set(['triceps_long'])
  layers('tension',[],null,null,local)
  assert.ok(head.visible)
  assert.equal(g.index,covered)
  layers('tension',[],null,null,local,{head:false})
  assert.equal(head.visible,false)
  assert.equal(g.index,whole)
})

test('男性头模双眼从正面可见，发型和五官共用一个不透明网格',()=>{
  const data=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
  const asset=parseGLB(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength))
  const scene=new Scene(),rig=createSkeleton(asset)
  anatomy(scene,asset,rig)
  const head=scene.getObjectByName('mannequin-head')
  const g=head.geometry
  assert.ok(g.index.array.every(i=>i<g.attributes.position.count))
  assert.equal(g.attributes.color.count,g.attributes.position.count)
  assert.equal(head.children.length,0)
  assert.ok(g.index.count/3<60000)
  // Local coordinates in metres for the v1.1 male rig. Check the nearest
  // front face so that an eyelid covering the iris also fails this test.
  const display=new Mesh(g,head.material)
  function brightness(x){
    const ray=new Raycaster(new Vector3(x,.056,.3),new Vector3(0,0,-1))
    const hit=ray.intersectObject(display)[0]
    assert.ok(hit)
    const {a,b,c}=hit.face
    return (g.attributes.color.getY(a)+g.attributes.color.getY(b)+g.attributes.color.getY(c))/3
  }
  for(const sign of [-1,1]){
    assert.ok(brightness(sign*.03)<.04)
    assert.ok(brightness(sign*.024)>.4)
    assert.ok(brightness(sign*.038)>.4)
  }
})
