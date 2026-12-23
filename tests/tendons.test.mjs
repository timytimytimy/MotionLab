import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Scene} from 'three'
import {parseGLB,createSkeleton} from '../src/human/skeleton.js'
import {anatomy} from '../src/render/anatomy.js'
import {buildTendonMask} from '../src/render/tendons.js'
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

test('每侧肌肉均有浅色过渡并保留肌腹，胸骨边缘和三头肌两端可见',()=>{
  assert.equal(cells.size,206)
  for(const {base,id,indices} of cells.values()){
    assert.ok(indices.some(i=>mask[i]>100),id)
    assert.ok(indices.some(i=>mask[i]===0),id)
    if(base.startsWith('triceps_')){
      assert.ok(indices.some(i=>position.getY(i)<1.07&&mask[i]>205),id+' elbow')
      assert.ok(indices.some(i=>position.getY(i)>1.23&&mask[i]>150),id+' upper')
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
