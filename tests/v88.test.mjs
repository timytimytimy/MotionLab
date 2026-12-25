import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {socket,socketForce,headPath,socketCone,ballRadius} from '../src/biomechanics/human/socket.js'
import {hipReference,voluntaryHip,hipDrive} from '../src/biomechanics/human/hip-dynamometry.js'
import {ribBridge} from '../src/biomechanics/human/section-load.js'
import {geometry} from '../src/biomechanics/human/leg/geometry.js'
import {compileHuman} from '../src/simulation/contract.js'
import {recordTrial,analyzeTrial,createTrialSession} from '../src/simulation/trial.js'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {detail} from '../src/presentation/physiology-panel.js'
import {dot,cross,mul,add,sub,norm} from '../packages/engine/motor.js'
import {motor} from '../src/biomechanics/human/motor.js'
import bench from '../src/motions/bench/index.js'
import squat from '../src/motions/squat/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const near=(x,y,tol=1e-7)=>assert.ok(Math.abs(x-y)<tol,x+' != '+y)
test('hip brim paths release continuously, including deep flexion',()=>{
 const s=compileHuman({}).personal.scale
 for(const x of [70,90,120,150,155]){
  const at=t=>geometry([t,-15,90,0],s)
  const g=at(x),a=at(x-.01),b=at(x+.01)
  for(const name of ['psoas','iliacus']){
   assert.ok(g[name].arms[0]>0)
   near(g[name].arms[0],(a[name].length-b[name].length)/(.02*Math.PI/180),1e-6)
  }
 }
})
test('measured angle cells never extrapolate or change the passive reference',()=>{
 const grid=[[30,60,90],[60,60,130],[30,90,80],[60,90,120]]
 near(voluntaryHip(grid,45,75),105)
 assert.equal(voluntaryHip(grid,61,75),null)
 assert.equal(voluntaryHip(grid,35,91),null)
 near(hipReference(75),227);assert.equal(hipReference(91),null)
 const b={arms:[[-.1],[.05]],tissues:[{idle:5,force:a=>5+1000*a*a}],caps:[1000,1]}
 near(hipDrive(b,[0,1],25).drive,.5)
 near(b.maxDrive[1],1)
 assert.equal(b.tissues[0].idle,5)
})
test('a hip test changes L3 drive and preserves demands on a cached pose',()=>{
 const s=createTrialSession(),t=recordTrial(squat,squat.makePreset(squat.initial),{},30,7)
 const run=t=>[...s.analyze(squat,t,{level:3})][0]
 const a=run(t),b=run({...t,controls:{...t.controls,tests:{hip:[[0,0,50],[30,0,150],[0,30,50],[30,30,150]]}}})
 assert.ok(!b.error&&b.simulation.motor.l.hipTest.drive<1)
 assert.equal(b.provenance.solve.reused,2)
 near(a.simulation.physiology.hip.l.net,b.simulation.physiology.hip.l.net)
 assert.ok(b.simulation.physiology.hip.l.dynamic<a.simulation.physiology.hip.l.dynamic)
})
test('rib reactions reproduce all three resultants with no local couples',()=>{
 const cuts=Array.from({length:17},(_,i)=>[.06*Math.sin(i/5),.02*i])
 const w=ribBridge(cuts,[.1,.4],1240,-60,75)
 near(w[5].force,1240);near(w[5].shear,-60);near(w[5].couple,75)
 for(let i=5;i<17;i++){
  const r=w[i].local
  near(w[i].couple-(w[i+1]?.couple??0),r.z*r.down-r.y*r.back)
 }
 const rotated=ribBridge(cuts.map(([a,b])=>[-b,a]),[-.4,.1],-60,-1240,75)
 w.forEach((v,i)=>{near(rotated[i].couple,v.couple);near(rotated[i].force,v.shear)})
 assert.throws(()=>ribBridge(Array(17).fill([0,0]),[0,0],100,0,0))
})
const neutral=s=>socket({['scapula_'+s]:{orientation:[0,0,0,1]}},s,1)
test('mirrored glenoid axes, surface point and anisotropic support',()=>{
 for(const s of ['l','r']){
  const g=neutral(s)
  near(dot(g.axis,g.apAxis),0);near(dot(g.axis,g.up),0)
  const f=add(mul(g.axis,100),g.apAxis,100*g.slopes[0])
  const h=socketForce(g,f)
  near(h.rimRatio,1);near(norm(h.point),ballRadius)
  near(h.ap,100*g.slopes[0])
  assert.ok(socketForce(g,add(f,g.apAxis)).geometricGapN>0)
  assert.ok(socketForce(g,add(f,g.apAxis,50)).deficitN>0)
  assert.equal(socketForce(g,[0,0,0]).point,null)
 }
})
test('a humeral wrap moves the force to the proximal tangent and preserves torque',()=>{
 const o=[-.08,.01,0],i=[.06,.01,0]
 const p=headPath(o,i,ballRadius)
 assert.ok(p.arc>0&&norm(sub(p.line,p.pull))>.01)
 near(norm(sub(cross(i,p.pull),cross(o,p.line))),0)
})
test('joint cone changes force sharing at fixed torque, including negative initial compression',()=>{
 const g=neutral('l'),net=mul(g.axis,-20)
 const projection=socketCone(g,net,[mul(g.axis,-1),g.axis])
 const problem={target:[10],arms:[[.1],[.1]],caps:[100,100],region:'shoulder',contacts:[{rows:[0,1],projection}]}
 const b=motor(problem,null,.1,{})
 near(b.forces[0]+b.forces[1],100,.001)
 near(b.forces[0],60,.001)
})
test('V87 migration, L4 tissue labels and honest socket warnings',()=>{
 const t=structuredClone(recordTrial(bench,bench.makePreset(bench.initial),{},100,9))
 t.spec.model=t.spec.environment.revision='studio-si/8'
 t.spec.solver='NE-Clarabel/8'
 const rows=[...analyzeTrial(bench,t)]
 assert.ok(rows.every(f=>f.provenance.migrated&&!f.error))
 assert.ok(rows.every(f=>f.outputs.shoulder!=='unsupported'))
 // Retain a true stress case after the reference pose regained support.
 const stress=recordTrial(bench,bench.makePreset('reference'),{},160,9)
 const f=[...analyzeTrial(bench,stress)].find(f=>f.outputs.shoulder==='unsupported')
 assert.ok(f)
 assert.ok(f.issues.some(x=>x.code==='socket-support'))
 assert.match(detail(f,'l',true),/关节盂支撑范围/)
 assert.match(detail(rows[0],'l',true),/胸廓分区传力/)
})
import {historyQuality} from '../src/simulation/demand.js'
test('unsupported shoulder contact marks subsequent estimates conditional',()=>{
 assert.deepEqual(historyQuality([{outputs:{shoulder:'unsupported'}},{}]),['partial','conditional'])
})
