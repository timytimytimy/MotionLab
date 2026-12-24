import {change} from '../simulation/kernel.js'
// A vanishing denominator has no meaningful percent. Keep the absolute delta.
export function compareValues(a,b,unit){
  if(!Number.isFinite(a)||!Number.isFinite(b))return {text:'—',ratio:null}
  const {delta}=change(a,b),n=unit==='N'?1:2
  if(Math.abs(delta)<.5*10**(-n))return {text:'持平',ratio:0}
  const absolute=b<(n===1?1:.1)
  const ratio=absolute?Math.sign(delta)*Math.min(1,Math.abs(delta)/(n===1?10:1)):delta/b
  const num=absolute?Math.abs(delta).toFixed(n)+' '+unit:
    Math.abs(ratio)<.0005?'<0.1%':(Math.abs(ratio)*100).toFixed(1)+'%'
  return {text:(delta>0?'↑ ':'↓ ')+num,ratio}
}
