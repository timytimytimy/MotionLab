import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import test from 'node:test'
import {Scene,Vector3} from 'three'
import {anatomy} from '../src/render/anatomy.js'
import {parseGLB,createSkeleton} from '../src/human/skeleton.js'
import {bindPose} from '../src/render/binding.js'
import {compileHuman} from '../src/simulation/contract.js'
import bench from '../src/motions/bench/index.js'

test('参考卧推全程，头模保持在凳面上方并贴近支撑面',()=>{
  const data=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
  const asset=parseGLB(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength))
  const scene=new Scene(),rig=createSkeleton(asset)
  const layers=anatomy(scene,asset,rig),pose=bindPose(rig)
  layers('tension',[])
  const head=scene.getObjectByName('mannequin-head')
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
