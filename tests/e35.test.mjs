import test from 'node:test'
import assert from 'node:assert/strict'
import {advance,linearize,series,solveSystem,span,section,pathAt} from '../packages/engine/index.js'
import {motor,restBetweenSets} from '../src/biomechanics/human/motor.js'
import {connectInverse} from '../src/simulation/inverse.js'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {respond} from '../src/simulation/response.js'
import {step} from '../src/simulation/motor-cycle.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const near=(x,y,tol=1e-8)=>assert(Math.abs(x-y)<tol,x+' ≠ '+y)
test('E3 · via, wrap, reflection, derivatives and domain rejection',()=>{
 const shape=(s,x)=>({points:[[-.2,.02*s,0],[.15,s*x,0],[.2,s*x,0]],wraps:[{radius:.043,center:[0,0,0]}]})
 const a=pathAt(([x])=>shape(1,x),[.025]),b=pathAt(([x])=>shape(-1,x),[.025])
 near(a.length,b.length);near(a.arms[0],b.arms[0]);near(a.arms[0],a.pieces[0].pull[1])
 assert.throws(()=>span([-1,0,0],[1,0,0],{radius:.1,center:[0,0,0]}))
 const samples=[[0,.1,.02],[1,.08,.02]]
 near(section(samples,.81).arm,.02)
 assert.throws(()=>section(samples,-.1))
})
test('E4 · single column across two blocks, series equilibrium and rest',()=>{
 const b={ids:['p'],axes:['a'],caps:[1000],arms:[[.03]],target:[12],region:'knee'}
 const x=solveSystem([b,{...b,axes:['b'],arms:[[-.02]],target:[-8]}],motor,null,.04)
 assert.equal(x.forces.length,1);near(x.forces[0],400,1e-5)
 assert.throws(()=>solveSystem([b,{...b,caps:[300]}],motor,null,.04))
 const v=series([1200,.2,.08,.2]),f=v.gain*750
 near(f+v.stiffness*v.compliance*f,750)
 near(series([1200,.2,.08,.2],1,0).gain,1)
 const rest=restBetweenSets(x.state,60)
 near(rest.fatigue[0],x.state.fatigue[0]*Math.exp(-60*.00149*15),1e-12)
 const y=solveSystem([{...b,target:[50]}],motor,x.state,.04)
 assert(y.parts[0].unmet>19)
})
test('E5 · analytical mass, locked reaction and unconstrained acceleration',()=>{
 const plant=linearize(([a])=>[{m:3,I:[1,1,2],pos:[2*Math.cos(a),2*Math.sin(a),0],q:[0,0,Math.sin(a/2),Math.cos(a/2)]}],[0])
 near(plant.M[0][0],14,1e-6);near(plant.gravity[0],6*9.81,1e-5)
 const o={force:[28],K:[[0]],D:[[0]]},s={q:[0],v:[0]}
 near(advance(plant,s,o,.01).v[0],.02)
 near(advance(plant,s,{...o,locked:[0]},.01).support[0],-28)
})
test('E5 · preload failure retained, no fictitious lift',async()=>{
 const m=(await import('../src/motions/sumo-deadlift/index.js')).default
 const frames=[...respond(m.createModel(),m.id,m.makePreset(m.initial),{control:'free',gripLimit:10},true,step)]
 assert.equal(frames.length,1)
 assert.equal(frames[0].simulation.motor.response.stop,'握力不足')
})

test('E3 · uniform geometric scaling in an independent anatomy',async()=>{
 const {example}=await import('../experiments/e35/independent.mjs')
 const a=example(),b=example(undefined,1.3)
 near(b.path.length,a.path.length*1.3)
 near(b.path.arms[1],a.path.arms[1]*1.3)
 near(b.segments[0].m,a.segments[0].m*1.3**3)
 near(b.segments[1].I[1],a.segments[1].I[1]*1.3**5)
})
