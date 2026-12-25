import {gunzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
const [root,id,mode='baseline']=process.argv.slice(2)
const use=p=>import(pathToFileURL(resolve(root,p)))
const {connectInverse}=await use('src/biomechanics/human/inverse.js')
connectInverse(gunzipSync(readFileSync(resolve(root,'vendor/clarabel/clarabel.wasm.gz'))))
const {recordTrial,analyzeTrial,createTrialSession}=await use('src/simulation/trial.js')
const m=(await use('src/motions/'+id+'/index.js')).default
const profiles={base:{},long:{height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03},
 stress:{height:1.68,kg:80,thigh:1.1,shin:.95,torso:.93,upper:.94,lower:.93,hip:1.08,shoulder:1.05}}
const hash=x=>createHash('sha256').update(JSON.stringify(x,(_,v)=>v&&typeof v==='object'&&!Array.isArray(v)?Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]])):v)).digest('hex')
const pose=f=>[f.joints,f.equipment,f.seconds,f.personalQ,f.angle,f.columnPose]
const net=f=>[f.simulation.inverse,f.error]
const motor=f=>{
 const b=f.simulation.motor
 if(!b)return null
 const {series,diagnosis,spine,...rest}=b
 return [rest,spine?.names,spine?.wall,spine?.air,spine?.unmet]
}
for(const [key,p] of Object.entries(profiles))for(const name of Object.keys(m.presets).filter(x=>x!=='custom')){
 const t=recordTrial(m,m.makePreset(name),p,id==='elbow-demo'?5:100,61)
 let rows
 if(mode==='level2')rows=[...analyzeTrial(m,t,{level:2})]
 else if(mode==='baseline'||mode==='v87cold')rows=[...analyzeTrial(m,t)]
 else{
  const session=createTrialSession()
  const run=(level,joint=true)=>[...session.analyze(m,t,{level,joint})]
  const a=run(1),b=run(2),c=run(3)
  rows=run(4)
  assert.equal(rows.length,61)
  for(const [i,f] of rows.entries()){
   assert.deepEqual(pose(a[i]),pose(f))
   assert.deepEqual(pose(b[i]),pose(f))
   assert.deepEqual(net(c[i]),net(f))
   assert.deepEqual(motor(c[i]),motor(f))
   assert.deepEqual(c[i].issues,f.issues)
   assert(!a[i].simulation.inverse&&!b[i].simulation.motor)
   assert(!c[i].simulation.motor?.series&&!c[i].simulation.motor?.spine?.discs)
  }
  if(mode==='fixed'){
   rows=run(4,false)
   for(const [i,f] of rows.entries())assert.deepEqual(net(b[i]),net(f))
  }
 }
 for(const f of rows){
  const b=f.simulation.motor
  console.log([id,key,name,f.index,+!!f.error,+(b?.unmet>.1),hash(pose(f)),hash(net(f)),hash(mode.startsWith("v87")?[b??null,f.simulation.physiology,f.simulation.tissues]:b??null),hash([f.issues,f.feasible,f.validity,f.outputs])].join(' '))
 }
}
