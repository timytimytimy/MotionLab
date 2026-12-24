import {openModel} from '../../../simulation/wasm/runtime.js'
import setup from './setup.json' with {type:'json'}
import shoulderSpec from '../../bench/wasm/model.json' with {type:'json'}
const mul=(a,s)=>a.map(v=>v*s)
const add=(a,b)=>a.map((v,i)=>v+b[i])
const down=deg=>[Math.sin(deg*Math.PI/180),-Math.cos(deg*Math.PI/180),0]
const weight=(items,v)=>items.map(({kg,point})=>({point,forceN:mul(v,9.81*kg)}))
const names=items=>items.map(x=>x.name)
const back=['iliocostalis','longissimus','multifidus']
const abs=['rectus','int_obl','ext_obl']
export async function create(spine,arm,wasmBinary){
 const {poses,groups,hip,fe,gravity,top,axis}=setup
 const core=await openModel({spec:{...setup.spec,bodies:[...names(gravity),'torso','torso']},xml:spine,wasmBinary})
 const shoulder=await openModel({spec:{...shoulderSpec,gravity:[0,0,0],bodies:[...names(poses.high.gravity),'hand']},xml:arm,wasmBinary})
 // One neutral spine configuration. Gravity, the rack load and the pressure
 // enter the acceleration equations linearly. Build coefficients in WASM.
 const neutral=[0,0,0],x=[1,0,0],y=[0,-1,0]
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
 function trunk({rack,pitch,pressure=12,ab,extraNm=0}){
  const [u,v]=down(pitch)
  const correction=rack==='low'?981*(-.003*v+.068*u):0
  const c=base.rows[fe]
  ab??=rack==='low'&&pressure===12?.15+.03*Math.max(0,Math.min(1,(14.697889020261211-pitch)/.580283723764685)):.15
  let free=offset+gx*u-gy*v+pressure*pr+perNm*(correction+extraNm),gain=0
  groups.forEach((g,i)=>{if(back.includes(g))gain+=c[i];else free+=c[i]*(abs.includes(g)?ab:.05)})
  const drive=-free/gain,forces={}
  if(!Number.isFinite(drive)||drive<0||drive>1)return {error:'capacity'}
  groups.forEach((g,i)=>{forces[g]=(forces[g]||0)+base.capacity[i]*(back.includes(g)?drive:abs.includes(g)?ab:.05)/2})
  return {drive,forces,free,gain,perNm}
 }
 const memo=new Map()
 function arms({rack,pitch,hand=0},direct=false){
  const {q,bar,gravity}=poses[rack],v=down(pitch)
  const loads=(a,b)=>[...weight(gravity,a),{point:bar,forceN:b}]
  if(direct)return shoulder.solve(q,loads(v,mul(v,hand)))
  if(!memo.has(rack)){
   const state=shoulder.system(q,loads(neutral,neutral))
   const delta=(a,b)=>shoulder.system(q,loads(a,b)).zero.map((z,i)=>z-state.zero[i])
   memo.set(rack,{state,X:delta(x,neutral),Y:delta(y,neutral),H:delta(neutral,mul(x,25)),V:delta(neutral,mul(y,25))})
  }
  const {state,X,Y,H,V}=memo.get(rack)
  const zero=state.zero.map((z,i)=>z+v[0]*(X[i]+hand*H[i]/25)-v[1]*(Y[i]+hand*V[i]/25))
  return shoulder.equilibrate({...state,zero})
 }
 return {trunk,arms}
}
