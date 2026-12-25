import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import test from 'node:test'
import {Scene,Vector3} from 'three'
import {anatomy} from '../src/render/anatomy.js'
import {parseGLB,createSkeleton} from '../src/human/skeleton.js'
import {bindPose} from '../src/render/binding.js'
import {compileHuman} from '../src/simulation/contract.js'
import bench from '../src/motions/bench/index.js'

import {readPortrait,applyPortrait,loadPortrait} from '../src/render/portrait.js'

const file=readFileSync(new URL('../assets/MotionLab-Portrait-V2.glb',import.meta.url))
const portrait=readPortrait(file.buffer.slice(file.byteOffset,file.byteOffset+file.length))
const preview={geometry:portrait.geometry,pixels:Uint8Array.of(100,90,80,255),width:1,height:1}

test('V2 单网格、UV 与内嵌 JPEG 保持对应，截断资源不能替换头模',async()=>{
  const {geometry:g,jpeg}=portrait
  assert.equal(g.index.count,53100*3)
  assert.equal(g.attributes.uv.count,g.attributes.position.count)
  assert.equal(g.attributes.normal.count,g.attributes.position.count)
  assert.ok(g.attributes.uv.array.every(x=>x>=0&&x<=1))
  assert.ok(g.attributes.position.array.every(Number.isFinite))
  assert.ok(g.index.array.every(i=>i<g.attributes.position.count))
  assert.deepEqual(Array.from(jpeg.slice(0,2)),[255,216])
  assert.deepEqual(Array.from(jpeg.slice(-2)),[255,217])
  await assert.rejects(loadPortrait(file.subarray(0,128)))
  const decoded=await loadPortrait(file,bytes=>{
    assert.deepEqual(bytes,jpeg)
    return {data:preview.pixels,width:1,height:1}
  })
  assert.deepEqual(decoded.pixels,preview.pixels)
})

for(const variant of ['V2','fallback'])test(variant+' 参考卧推全程，头模保持在凳面上方并贴近支撑面',()=>{
  const data=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
  const asset=parseGLB(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength))
  const scene=new Scene(),rig=createSkeleton(asset)
  const layers=anatomy(scene,asset,rig),pose=bindPose(rig)
  layers('tension',[])
  const head=scene.getObjectByName('mannequin-head')
  if(variant==='V2'){
    layers('bones',[])
    applyPortrait(head,preview)
    assert.equal(head.parent,rig.bones.head)
    assert.equal(head.visible,false)
    assert.equal(head.material.map.flipY,false)
    assert.equal(head.material.map.colorSpace,'srgb')
    layers('tension',[])
    assert.ok(head.visible)
  }
  const pos=head.geometry.attributes.position,v=new Vector3()
  const model=bench.createModel(compileHuman({}))
  const p=bench.makePreset(bench.initial)
  try{
    for(let i=0;i<=60;i++){
      const frame=model.solve(p,i/60,{kg:100,massKg:100,motor:true,inverse:false,muscles:false,column:true})
      pose(frame)
      scene.updateMatrixWorld()
      let gap=Infinity
      for(let j=0;j<pos.count;j++){
        v.fromBufferAttribute(pos,j).applyMatrix4(head.matrixWorld)
        if(Math.abs(v.x)<.1495&&Math.abs(v.z-.256)<.615)gap=Math.min(gap,v.y)
      }
      assert.ok(gap>=0&&gap<.002,'frame '+i+' gap '+gap+' m')
    }
  }finally{model.local?.dispose()}
})
