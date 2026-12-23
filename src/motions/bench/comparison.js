import {asym} from './effort.js'
import {change} from '../../simulation/kernel.js'
import {sample,regions,cellRegion} from './tension.js'
import {depth} from './solver.js'
import {moments,jointNames} from './moments.js'

export const mainKeys=['2','major','0','1','3','6']
export const extraKeys=regions.map((_,i)=>String(i)).filter(k=>!mainKeys.includes(k))
export const jointKeys=Object.keys(jointNames)
export const label=k=>jointNames[k]?jointNames[k]+'关节':k==='major'?'胸大肌':k==='group'?'伸肘辅助':regions[k][0]
export const unit=k=>jointNames[k]||k==='group'?'N·m':'N'
export const targets=k=>k==='major'?[...regions[0][2],...regions[1][2]]:regions[k]?.[2]??[]
export function value(state,k){
  if(jointNames[k])return state.torque[k]
  if(k==='group')return state.heat.extensionNm
  const a=state.heat.sums
  return !a?null:k==='major'?a[0]+a[1]:a[k]
}
// A vanishing denominator has no meaningful percent. Keep the absolute delta.
export function difference(a,b,k){
  if(!Number.isFinite(a)||!Number.isFinite(b))return {text:'—',ratio:null}
  const {delta}=change(a,b),n=unit(k)==='N'?1:2
  if(Math.abs(delta)<.5*10**(-n))return {text:'持平',ratio:0}
  const absolute=b<(n===1?1:.1)
  const ratio=absolute?Math.sign(delta)*Math.min(1,Math.abs(delta)/(n===1?10:1)):delta/b
  const num=absolute?Math.abs(delta).toFixed(n)+' '+unit(k):
    Math.abs(ratio)<.0005?'<0.1%':(Math.abs(ratio)*100).toFixed(1)+'%'
  return {text:(delta>0?'↑ ':'↓ ')+num,ratio}
}
export function sourceLabel(r){
  if(r?.error)return r.pending?'求解中':'无解'
  if(r?.unverified)return '跨姿态估算'
  if(r?.source==='opensim-wasm')return r.interpolated?(r.refining?'补算中':'本机插值'):'本机直解'
  return r?.source==='opensim-clip'?'预计算':'采样表'
}
export function comparable(a,b){
  return ![a,b].some(r=>r?.error||r?.unverified||r?.preparing||r?.refining&&r?.interpolated)
}
export function differenceColors(current,reference){
  const palette={}
  function tint(k){
    const {ratio:r}=difference(value(current,k),value(reference,k),k)
    if(r==null||r===0)return 0xa4a7af
    const dest=r>0?[255,49,63]:[39,141,255]
    const mix=Math.min(1,Math.sqrt(Math.abs(r)/.12))
    return [179,182,189].reduce((c,x,i)=>256*c+Math.round(x+(dest[i]-x)*mix),0)
  }
  for(const [mesh,i] of Object.entries(cellRegion))palette[mesh]=tint(i)
  palette.triceps_medial=palette.triceps_lateral=tint('group')
  return palette
}
// Mirror the rig's actual shoulder trajectory for lookup, including travel at lockout.
function sampleHeat(p,t,{kg,level,shift,supported,strength,model,side},role="reference"){
  const k=depth(t)
  return supported?(model?.source?.read??sample)(p,{t,k,r:{retract:p.r.retract-p.r.travel*(1-k)}},kg,level,shift,strength,role,side):{error:'此人体未采样'}
}
export function estimate(p,t,options){
  const {model,side,kg}=options
  const heat=sampleHeat(p,t,options)
  let otherHeat
  if(asym(p.effort))otherHeat=sampleHeat(p,t,{...options,side:side==='l'?'r':'l'},'otherReference')
  else model.source?.stop?.('otherReference')
  return {heat,otherHeat,torque:moments(model.geometry(p,t)[side],kg,p,side)}
}
export function trajectory(p,key,options){
  // Keep gaps for unsolved frames. Muscle sampling depends only on depth and retraction.
  const torque=jointNames[key]
  if(!torque && options.suppress)return Array(201).fill(null)
  const values=[]
  for(let i=0;i<=200;i++){
    const t=i/200
    const point=torque?moments(options.model.geometry(p,t)[options.side],options.kg,p,options.side)[key]:
      value({heat:sampleHeat(p,t,options,'chart')},key)
    values.push(Number.isFinite(point)?point:null)
  }
  return values
}
