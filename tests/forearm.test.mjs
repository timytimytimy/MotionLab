import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Scene,Vector3} from 'three'
import {parseGLB,createSkeleton} from '../src/human/skeleton.js'
import {anatomy} from '../src/render/anatomy.js'
import {bindPose} from '../src/render/binding.js'
import bench from '../src/motions/bench/index.js'
import meta from '../assets/human-muscle-rig.json' with {type:'json'}

const file=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
const asset=parseGLB(file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength))
const rig=createSkeleton(asset),scene=new Scene()
const layers=anatomy(scene,asset,rig)
const mesh=scene.children.find(m=>m.isSkinnedMesh&&m.material.bumpMap)
const {position:p,skinIndex,skinWeight,palette}=mesh.geometry.attributes
const idx=mesh.geometry.index.array
const raw=asset.gltf.meshes[0].primitives.find(p=>p.extras.layer==='muscles')
const n=asset.gltf.accessors[raw.attributes.POSITION].count
const acc=asset.gltf.accessors[raw.indices]
const original=new Uint16Array(asset.buffer,asset.offset+asset.gltf.bufferViews[acc.bufferView].byteOffset,acc.count)
const point=i=>new Vector3().fromBufferAttribute(p,i)
const cross=(a,b,c)=>point(b).sub(point(a)).cross(point(c).sub(point(a)))

test('前臂细分保持原始三角面朝向、肌肉分区和有效蒙皮',()=>{
  assert.ok(p.count>n&&p.count<n*1.15)
  assert.ok(idx instanceof Uint32Array)
  for(let i=0;i<p.count;i++){
    let sum=0
    for(let j=0;j<4;j++){
      assert.ok(skinIndex.getComponent(i,j)<rig.skeleton.bones.length)
      const w=skinWeight.getComponent(i,j)
      assert.ok(w>=0&&w<=1)
      sum+=w
    }
    assert.ok(Math.abs(sum-1)<1e-5)
  }
  let k=0
  for(let j=0;j<original.length;j+=3){
    const a=original[j],b=original[j+1],c=original[j+2]
    if(a===idx[k]&&b===idx[k+1]&&c===idx[k+2]){k+=3;continue}
    const cell=palette.getX(a),normal=cross(a,b,c)
    const split=(i,j)=>Math.min(p.getY(i),p.getY(j))>=.825&&point(i).distanceTo(point(j))>=.01
    const pieces=1+Number(split(a,b))+Number(split(b,c))+Number(split(c,a))
    assert.ok(pieces>1)
    for(let m=0;m<pieces;m++,k+=3){
      const x=idx[k],y=idx[k+1],z=idx[k+2]
      assert.ok([x,y,z].every(i=>i<p.count&&palette.getX(i)===cell))
      assert.ok(cross(x,y,z).dot(normal)>0)
    }
  }
  assert.equal(k,idx.length)
})

test('双侧前臂跟随卧推全程，肘腕与动作帧一致，肌腱开关不改变形状',()=>{
  const apply=bindPose(rig),model=bench.createModel()
  const cells=new Set(meta.structures.filter(s=>s.base==='brachioradialis').map(s=>s.cell))
  const ids=Array.from({length:p.count},(_,i)=>i).filter(i=>cells.has(Math.floor(palette.getX(i)*512)))
  assert.ok(ids.some(i=>i>=n))
  for(const id of ['optimal','narrow','wide','open','tucked','wrist']){
    const params=bench.makePreset(id)
    for(const t of [0,.23,.51,.78,1]){
      const frame=model.solve(params,t)
      apply(frame)
      layers.animate(frame)
      for(const side of ['l','r']){
        const arm=frame[side]
        for(const [joint,goal] of [['forearm',arm.E],['hand',arm.W]]){
          const at=rig.bones[joint+'_'+side].getWorldPosition(new Vector3())
          assert.ok(at.distanceTo(goal)<1e-5)
        }
      }
      const samples=ids.map(i=>mesh.getVertexPosition(i,new Vector3()))
      assert.ok(samples.every(v=>v.toArray().every(Number.isFinite)))
      if(t!==.51)continue
      for(const tendons of [false,true]){
        layers('tension',[],null,null,null,{tendons})
        layers.animate(frame)
        assert.ok(ids.every((i,j)=>mesh.getVertexPosition(i,new Vector3()).equals(samples[j])))
      }
    }
  }
})

test('伸肌近端跟随肱骨，往返播放不累积肘部形变',()=>{
  const names=new Set(['extensor_carpi_radialis_longus','extensor_carpi_radialis_brevis',
    'extensor_digitorum','extensor_carpi_ulnaris'])
  const pins=meta.structures.filter(s=>names.has(s.base)).map(s=>{
    const {joint,offset}=s.attachments[0]
    const origin=new Vector3(...meta.joints.find(j=>j.name===joint).position).add(new Vector3(...offset))
    let min=Infinity,index
    for(let i=0;i<n;i++){
      if(Math.floor(palette.getX(i)*512)!==s.cell)continue
      const distance=point(i).distanceTo(origin)
      if(distance<min){min=distance;index=i}
    }
    assert.ok(min<.006,s.id)
    const bone=rig.bones[joint]
    const local=point(index).applyMatrix4(rig.skeleton.boneInverses[rig.skeleton.bones.indexOf(bone)])
    return {index,local,bone,id:s.id}
  })
  assert.equal(pins.length,8)
  const model=bench.createModel(),apply=bindPose(rig)
  function update(frame){
    apply(frame)
    layers.animate(frame)
  }
  const first=model.solve(bench.makePreset('optimal'),.215)
  update(first)
  const before=p.array.slice()
  let moved=false
  for(const preset of ['optimal','narrow','wide','open','tucked','wrist','shrug']){
    const params=bench.makePreset(preset)
    for(let j=0;j<=20;j++){
      update(model.solve(params,j/20))
      for(const {index,local,bone,id} of pins){
        const vertex=mesh.getVertexPosition(index,new Vector3())
        const attached=local.clone().applyMatrix4(bone.matrixWorld)
        assert.ok(vertex.distanceTo(attached)<.001,id)
      }
      if(j===10)moved||=before.some((x,i)=>Math.abs(x-p.array[i])>.001)
    }
  }
  assert.ok(moved)
  update(first)
  assert.deepEqual(p.array,before)
})
