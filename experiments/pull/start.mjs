// Reproduce the constrained start search, optionally rescore with native OpenSim.
import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import {groups} from '../../src/families/lower-body/recruit.js'
import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
const score=([glute,,ham])=>Math.sqrt(glute*ham)
for(const motion of [conv,sumo]){
 const model=motion.createModel(),old=motion.makePreset('legacy'),base=motion.makePreset('standard')
 const t=motion.start,v0=model.measure(old,t),r0=model.muscleAt(old,t,'l')
 const grid=[]
 let total=0
 for(let hip=old.hip+1;hip<=motion.fields.find(f=>f.key==='hip').max;hip++)
 for(let distance=9;distance<=11;distance++)
 for(let kneeStart=40;kneeStart<=85;kneeStart+=5){
  total++
  const p={...base,hip,distance,kneeStart},g=model.geometry(p,t),v=model.measure(p,t)
  const S=model.dimensions.shoulder
  const lead=100*(g.hip.z+S.y*Math.sin(g.pitch)+S.z*Math.cos(g.pitch)-g.bar.z)
  if(lead<0||lead>6||g.contact.along<.02||g.contact.along>.10||
    v.l.kneeAngle>v0.l.kneeAngle-5||v.l.kneeExtension<20||Math.abs(v.systemZ-v0.systemZ)>.25)continue
  const r=model.muscleAt(p,t,'l')
  if(r.limited.length||r.upperError||r.upperForces[0]>1.15*r0.upperForces[0])continue
  let drift=0,barShift=0
  for(let i=0;i<=100;i++){
   const q=model.geometry(p,t+(.46-t)*i/100)
   drift=Math.max(drift,Math.abs(q.legs.l.cop.z-g.legs.l.cop.z))
   if(q.bar.y<=q.legs.l.K.y)barShift=Math.max(barShift,Math.abs(q.bar.z-g.bar.z))
  }
  if(drift>.0001||barShift>.005)continue
  grid.push({p,t,score:score(r.sums),drift,barShift,hip:g.hip,bar:g.bar,pitch:g.pitch,toe:g.toe,
   legs:['l','r'].map(s=>['H','K','A'].map(k=>g.legs[s][k]))})
 }
 const best=grid.sort((a,b)=>b.score-a.score)[0]
 console.log(motion.id,total,grid.length,best.p,best.score,best.drift,best.barShift)
 assert.deepEqual(best.p,base)
 if(process.argv[2]){
  const ref=spawnSync('python3',['experiments/pull/reference.py',process.argv[2]],{input:JSON.stringify(grid),encoding:'utf8'})
  assert.equal(ref.status,0,ref.stderr)
  const native=JSON.parse(ref.stdout).map(({p,ref})=>({p,score:score(groups.map(g=>g.indices.reduce((x,i)=>x+ref[0].y[i],0)))})).sort((a,b)=>b.score-a.score)
  console.log('OpenSim top',native.slice(0,2))
  assert.deepEqual(native[0].p,best.p)
 }
}
