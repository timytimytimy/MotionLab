import {spineBalance} from '../../../biomechanics/human/spine.js'
import {cachedEquilibrium} from '../../../../packages/optimizer-clarabel/equilibrium.js'
import {contact,cavity,advance} from './coupling.js'
import girdle from './girdle.json' with {type:'json'}
import setup from './setup.json' with {type:'json'}
import shoulderSpec from '../../bench/wasm/model.json' with {type:'json'}
const mul=(a,s)=>a.map(v=>v*s)
const add=(a,b)=>a.map((v,i)=>v+b[i])
const down=deg=>[Math.sin(deg*Math.PI/180),-Math.cos(deg*Math.PI/180),0]
const weight=(items,v)=>items.map(({kg,point})=>({point,forceN:mul(v,9.81*kg)}))
const back=['iliocostalis','longissimus','multifidus']
const abs=['rectus','int_obl','ext_obl']
export function prepared(compiled){
 return assemble(null,{equilibrate:cachedEquilibrium(shoulderSpec)},compiled)
}
export function assemble(core,shoulder,compiled){
 const {poses,groups,hip,fe,gravity,top,axis}=setup
 // One neutral spine configuration. Gravity, the rack load and the pressure
 // enter the acceleration equations linearly. Build coefficients in WASM.
 const neutral=[0,0,0],x=[1,0,0],y=[0,-1,0]
 function generate(){
  const basis=(v,w,p)=>core.system(core.defaults,[...weight(gravity,v),
    {point:add(hip,[-.107,.521,0]),forceN:mul(w,981)},
    {point:top,forceN:mul(axis,p*Math.PI*10)}])
  const base=basis(neutral,neutral,0),offset=base.zero[fe]
  const response=(v,w,p)=>basis(v,w,p).zero[fe]-offset
  const gx=response(x,x,0),gy=response(y,y,0),pr=response(neutral,neutral,12)/12
  // A unit force couple measures acceleration per Nm for arbitrary bar offsets.
  const torque=core.system(core.defaults,[...weight(gravity,neutral),
    {point:[1,0,0],forceN:[0,100,0]},{point:neutral,forceN:[0,-100,0]}]).zero[fe]
  const perNm=(torque-offset)/100
  return {base:{capacity:base.capacity,rows:{[fe]:base.rows[fe]}},offset,gx,gy,pr,perNm}
 }
 const spine=compiled?.spine??generate()
 const {base,offset,gx,gy,pr,perNm}=spine
 function trunk({rack,pitch,pressure=12,ab,extraNm=0,power=1}){
  const [u,v]=down(pitch)
  const correction=rack==='low'?981*(-.003*v+.068*u):0
  const c=base.rows[fe]
  ab??=rack==='low'&&pressure===12 ? .15+.03*Math.max(0,Math.min(1,(14.697889020261211-pitch)/.580283723764685)):.15
  const solution=spineBalance({offset:offset+gx*u-gy*v+pressure*pr+perNm*(correction+extraNm),
   limit:Math.max(1,power),coefficients:c,capacity:base.capacity,drives:groups.map(g=>back.includes(g)?null:abs.includes(g)?ab:.05)})
  if(solution.error)return solution
  const forces={}
  groups.forEach((g,i)=>{forces[g]=(forces[g]||0)+solution.active[i]/2})
  const {drive,free,gain,residual}=solution
  return {drive,forces,free,gain,perNm,residual}
 }
 const scaled=new WeakMap()
 const memo=new Map(Object.entries(compiled?.arms??{}))
 function arms({rack,pitch,hand=0,scapula=0,patch=0,power=1,armGravity,barGravity,wrench},direct=false){
  if(Math.abs(scapula)>4)return {error:'girdle-range'}
  const {q,bar,gravity}=scapula?interpolatePose(girdle[rack],-scapula):poses[rack],v=armGravity??down(pitch),wBar=barGravity??v
  const patchPoint=[bar[0],bar[1],.11]
  const loads=(a,b,w=neutral)=>[...weight(gravity,a),{point:bar,forceN:b},{point:patchPoint,forceN:w}]
  if(wrench&&(direct||scapula))throw Error('手部力矩仅适用于标定姿态')
  if(direct||scapula)return shoulder.solve(q,loads(v,mul(wBar,hand),mul(wBar,patch)),Array(shoulderSpec.muscles.length).fill(power))
  if(!memo.has(rack)){
   const state=shoulder.system(q,loads(neutral,neutral))
   const delta=(a,b,w)=>shoulder.system(q,loads(a,b,w)).zero.map((z,i)=>z-state.zero[i])
   // Move 25 N by -4 cm in local Y. The difference is a +1 Nm hand
   // couple about OpenSim Z, with exactly zero net force.
   const shifted=loads(neutral,mul(x,25)),H=delta(neutral,mul(x,25))
   shifted[gravity.length].point=add(bar,[0,-.04,0])
   const M=shoulder.system(q,shifted).zero.map((z,i)=>z-state.zero[i]-H[i])
   memo.set(rack,{state,M,X:delta(x,neutral),Y:delta(y,neutral),H,V:delta(neutral,mul(y,25)),P:delta(neutral,neutral,mul(x,25)),Q:delta(neutral,neutral,mul(y,25))})
  }
  const {state,X,Y,H,V,P,Q,M}=memo.get(rack)
  const zero=state.zero.map((z,i)=>z+v[0]*X[i]-v[1]*Y[i]+(wrench?
   (wrench.hand[0]*H[i]-wrench.hand[1]*V[i]+wrench.patch[0]*P[i]-wrench.patch[1]*Q[i])/25+wrench.moment*M[i]:
   (wBar[0]*(hand*H[i]+patch*P[i])-wBar[1]*(hand*V[i]+patch*Q[i]))/25))
  if(power===1)return shoulder.equilibrate({...state,zero})
  // Scale only active muscle columns, never external loads or auxiliary controls.
  if(!scaled.has(state))scaled.set(state,new Map())
  const cache=scaled.get(state)
  if(!cache.has(power)){
   const capacity=state.capacity.map(v=>v*power)
   const rows=state.rows.map(row=>row.map((v,i)=>i<capacity.length?v*power:v))
   cache.set(power,{...state,capacity,rows})
  }
  return shoulder.equilibrate({...cache.get(power),zero})
 }
 function coupled(p){
  const load=contact(p),air=cavity(p)
  if(!load.closed||air.slack)return {error:'boundary'}
  const core=trunk({...p,pressure:air.pressure,ab:.05+.2*p.wall})
  if(core.error)return {error:core.error}
  return {core,load,air}
 }
 function trial(p){
  const base=coupled(p)
  if(base.error)return base
  const rows=advance(p,base.core),ref=advance({...p,pulse:0},base.core)
  const frame=rows[p.index]
  const angle=p.pitch+frame.lumbar+frame.thoracic
  const arm=arms({rack:p.rack,pitch:angle,hand:frame.hand,scapula:frame.scapula,patch:frame.back*p.share/2},true)
  // Sagittal bar position relative to the hip already includes the two
  // rotations. Remove the rigid-bar displacement before applying its moment.
  const h=p.rack==='high' ? .521 : .453,x=p.rack==='high'?-.107:-.11
  const lever=deg=>{const [u,v]=down(deg);return h*u-x*v}
  const rigid=lever(p.pitch+frame.lumbar)-lever(p.pitch)
  const hold=trunk({...p,pitch:p.pitch+frame.lumbar,pressure:frame.pressure,ab:.05+.2*p.wall,extraNm:-981*(frame.barMm/1000-rigid)})
  const posterior=back.map(g=>({name:g,active:base.core.forces[g]*(1-frame.release),hold:hold.forces?.[g]}))
  return {rows,ref,frame,posterior,hold:hold.drive,active:frame.drive,arm:arm.y,armError:arm.error,gh:arm.reactionN,
   contact:base.load,air:base.air}
 }
 return {trunk,arms,coupled,trial,coefficients:()=>({spine,arms:Object.fromEntries(memo)})}
}

// Wrist-matched poses from Python IK, interpolated in generalized coordinates.
// Reassemble positions and solve forces in OpenSim at the requested pose.
function interpolatePose(poses,r){
 const i=Math.min(7,Math.floor(r+4)),t=r+4-i,a=poses[i],b=poses[i+1]
 const mix=(u,v)=>u.map((x,j)=>x+t*(v[j]-x))
 return {q:mix(a.q,b.q),bar:mix(a.bar,b.bar),gravity:a.gravity.map((body,j)=>({...body,point:mix(body.point,b.gravity[j].point)}))}
}
