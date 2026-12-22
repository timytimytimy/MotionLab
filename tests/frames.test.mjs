import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {build} from 'esbuild'
import {bodyProfile} from '../src/shared/body.js'
import {createSkeleton,parseGLB,skinNodes} from '../src/shared/skeleton.js'
import {bindPose} from '../src/shared/binding.js'
import bench from '../src/motions/bench/index.js'
import demo from '../src/motions/elbow-demo/index.js'
import {stickFigure} from '../examples/stick-figure.js'

test('两个动作在无 GLB、渲染器和 DOM 的环境中可独立求解',async()=>{
  const result=await build({entryPoints:['src/motions/bench/index.js','src/motions/elbow-demo/index.js'],
    bundle:true,write:false,outdir:'unused',metafile:true,platform:'node'})
  assert.ok(!Object.keys(result.metafile.inputs).some(k=>/human-muscle-rig|avatar\.js|anatomy\.js|scene\.js/.test(k)))
  for(const m of [bench,demo]){
    const model=m.createModel(),p=m.makePreset(m.initial)
    const first=model.solve(p,.51), json=JSON.stringify(first)
    model.solve(p,.9)
    assert.equal(JSON.stringify(first),json)
    const copy=JSON.parse(json)
    assert.deepEqual(structuredClone(first),first)
    assert.equal(copy.motionId,m.id)
    const svg=stickFigure(copy)
    assert.equal(svg.match(/<line /g).length,Object.keys(first.joints).length-(m===demo?1:0))
    assert.doesNotMatch(svg,/NaN|Infinity/)
  }
})

test('重排模型节点不影响骨架，所有卧推预设可在独立显示骨架重放',()=>{
  const b=readFileSync('assets/human-muscle-rig.glb')
  const asset=parseGLB(b.buffer.slice(b.byteOffset,b.byteOffset+b.length))
  const {nodes,skins}=asset.gltf
  for(const n of nodes)if(n.children)n.children=n.children.map(i=>i+1)
  nodes.unshift({name:'unrelated'})
  skins[0].joints=skins[0].joints.map(i=>i+1)
  assert.deepEqual(skinNodes(asset),bodyProfile().nodes)
  const visual=createSkeleton(asset),apply=bindPose(visual)
  const model=bench.createModel()
  for(const key of Object.keys(bench.presets)){
    for(const t of [0,.23,.51,.78,1]){
      const frame=model.solve(bench.makePreset(key),t)
      apply(JSON.parse(JSON.stringify(frame)))
      for(const [name,b] of Object.entries(visual.bones)){
        assert.deepEqual(b.matrixWorld.elements.slice(12,15).map(n=>n||0),frame.joints[name].world.map(n=>n||0))
      }
      const bone=visual.bones.hand_l.matrixWorld.elements
      assert.ok(Math.hypot(...['x','y','z'].map((k,i)=>bone[12+i]-frame.l.W[k]))<1e-6)
    }
  }
})

test('同层级骨骼可重命名，缺失映射不能静默套用',()=>{
  const model=demo.createModel(),frame=model.solve({angle:95},.25)
  const body=structuredClone(bodyProfile())
  const rename=name=>name==='forearm_l'?'left_elbow':name
  for(const n of body.nodes){n.name=rename(n.name);n.parent=rename(n.parent)}
  const target=createSkeleton(body)
  assert.throws(()=>bindPose(target)(frame),/缺少骨骼|层级/)
  bindPose(target,{left_elbow:'forearm_l'})(frame)
  assert.deepEqual(target.bones.left_elbow.quaternion.toArray(),frame.joints.forearm_l.rotation)
})

test('人体参数共享，质量只改变力矩，快路径与完整帧一致',()=>{
  const model=bench.createModel(),p=bench.makePreset('optimal')
  assert.deepEqual(demo.createModel().dimensions,model.dimensions)
  const a=model.solve(p,.51,{massKg:100}), b=model.solve(p,.51,{massKg:200})
  assert.deepEqual(a.joints,b.joints)
  assert.equal(b.moments.l.S,2*a.moments.l.S)
  assert.equal(a.equipment.bar.massKg,100)
  assert.ok(a.highlights.l.serratus_anterior>0)
  assert.deepEqual(model.geometry(p,.51).l.E,a.l.E)
  assert.throws(()=>model.solve(p,.2,{massKg:-1}))
})
