import test from 'node:test'
import assert from 'node:assert/strict'
import {Vector3} from 'three'
import {closeChain} from '../src/kinematics/closure.js'
import {sampleGirdle} from '../src/human/shoulder.js'
import {createRig,sides} from '../src/motions/bench/solver.js'
import {makePreset,presets} from '../src/motions/bench/presets.js'

const v=(...p)=>new Vector3(...p)
const near=(x,y,eps=1e-6)=>assert.ok(Math.abs(x-y)<eps,`${x} vs ${y}`)

test('两段链保持长度，参考点决定分支，不可达或分支不明时拒绝拉伸',()=>{
  const chain={start:v(),end:v(2,0,0),first:Math.SQRT2,second:Math.SQRT2,preferred:v(3,-2,0)}
  near(closeChain(chain).point.distanceTo(v(1,-1,0)),0)
  assert.throws(()=>closeChain({...chain,end:v(3,0,0)}),RangeError)
  assert.throws(()=>closeChain({...chain,preferred:v(1,0,0)}),RangeError)
  near(closeChain({...chain,first:1,second:1}).point.distanceTo(v(1,0,0)),0)
})

test('肩带参考表覆盖控制边界，三线性插值保持基准与中点',()=>{
  for(const r of [-25,-1,0,4,10,20])assert.deepEqual(sampleGirdle(r,0,4).slice(0,3),[0,0,0])
  assert.deepEqual(sampleGirdle(0,0,4),Array(6).fill(0))
  const avg=Array(6).fill(0)
  for(const r of [15,20])for(const l of [20,25])for(const u of [28,32])
    sampleGirdle(r,l,u).forEach((n,i)=>avg[i]+=n/8)
  sampleGirdle(17.5,22.5,30).forEach((n,i)=>near(n,avg[i],1e-12))
  assert.throws(()=>sampleGirdle(0,26,4),RangeError)
})

test('直接测量两块骨骼上的肩锁点，双侧闭合、骨长、握杠、帧连续性和快路径一致',()=>{
  const rig=createRig()
  // Freeze local coordinates before any solve. Do not derive the residual
  // from the diagnostic returned by the solver.
  const probes=sides.map(s=>{
    const clav=rig.bones['clavicle_'+s],scap=rig.bones['scapula_'+s]
    const ac=v(...rig.body.landmarks.ac[s]).sub(v(...rig.body.axes[clav.parent.name].position))
    const c=ac.clone().sub(clav.position),b=ac.clone().sub(scap.position)
    const length=b.distanceTo(rig.bones['upper_arm_'+s].position)
    return {s,clav,scap,c,b,length}
  })
  for(const id in presets){
    const p=makePreset(id)
    const last={}
    let gap=0,travel=0,start
    for(let i=0;i<=400;i++){
      const t=i/400,fast=rig.solve(p,t,true),frame=rig.solve(p,t)
      for(const {s,clav,scap,c,b,length} of probes){
        const arm=frame[s],a=clav.localToWorld(c.clone()),other=scap.localToWorld(b.clone())
        gap=Math.max(gap,a.distanceTo(other))
        near(a.distanceTo(v(...arm.girdle.ac)),0)
        near(a.distanceTo(arm.S),length)
        near(a.distanceTo(clav.getWorldPosition(v())),c.length())
        near(rig.bones['hand_'+s].localToWorld(v(...rig.body.palms[s])).distanceTo(arm.G),0)
        for(const key of ['S','E','W','G'])near(arm[key].distanceTo(fast[s][key]),0)
        if(last[s])assert.ok(a.distanceTo(last[s])<.002,id)
        last[s]=a
        if(s==='l'){
          start??=a
          travel=Math.max(travel,a.distanceTo(start))
        }
      }
    }
    assert.ok(gap<1e-6,id)
    if(['neutralScapula','still','diff'].includes(id))near(travel,0)
    if(id==='optimal'||id==='shrug'){
      assert.ok(travel>(id==='shrug'?.015:.005))
      console.log(id,'max AC gap (mm)',gap*1000,'peak excursion (mm)',travel*1000)
    }
  }
})

test('后缩目标相同时，实际臂向影响肩胛与锁骨，独立编辑不串侧，跳帧可复现',()=>{
  const rig=createRig()
  const read=p=>{
    const f=rig.solve(p,.51)
    return {q:rig.bones.scapula_l.quaternion.clone(),ac:v(...f.l.girdle.ac),r:f.r.girdle.ac}
  }
  const p=makePreset('optimal'),a=read(p)
  for(const id of ['narrow','tucked']){
    const b=read(makePreset(id))
    assert.ok(b.q.angleTo(a.q)>.005)
    assert.ok(b.ac.distanceTo(a.ac)>.00005)
  }
  const single=structuredClone(p)
  single.l.flare=35
  assert.deepEqual(read(single).r,a.r)
  rig.solve(makePreset('shrug'),.78)
  assert.deepEqual(read(p),a)
})
