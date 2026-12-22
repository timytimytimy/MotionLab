import { test } from 'node:test'
import assert from 'node:assert/strict'
import { build } from 'esbuild'
import { readFileSync } from 'node:fs'
import { createRig,parseGLB } from '../src/motions/bench/solver.js'
import meta from '../assets/human-muscle-rig.json' with {type:'json'}
import {bodyDimensions} from '../src/motions/bench/dimensions.js'
import {Group,Box3} from 'three'
test('杠铃实体的端点、片径、力环和内挡肩均为实际米制尺寸',async()=>{
  const {outputFiles}=await build({entryPoints:['src/motions/bench/scene.js'],bundle:true,write:false,loader:{'.glb':'binary'},format:'esm',minify:true})
  const {buildBar}=await import('data:text/javascript;base64,'+Buffer.from(outputFiles[0].contents).toString('base64'))
  const bar=new Group()
  buildBar(bar,null)
  const box=new Box3().setFromObject(bar)
  const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-6)
  near(box.max.x,1.10);near(box.min.x,-1.10)
  near(box.max.y-box.min.y,.45)
  const pair=r=>bar.children.filter(c=>c.geometry.parameters.radiusTop!=null&&Math.abs(c.geometry.parameters.radiusTop-r)<1e-7)
  const rings=pair(.0148)
  assert.equal(rings.length,2)
  near(rings[1].position.x-rings[0].position.x,.81)
  const collars=pair(.042)
  near(collars[1].position.x-collars[0].position.x+collars[0].geometry.parameters.height,1.32)
})
test('肩外宽和臂长按原始网格和骨架计算',()=>{
  const bytes=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
  const asset=parseGLB(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength))
  const d=bodyDimensions(asset,createRig(asset),meta)
  assert.deepEqual([d.height,d.outer,d.upper,d.lower,d.arm].map(n=>Math.round(n*1000)),[1717,457,271,248,518])
})
