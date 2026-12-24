import {canMatch} from '../../biomechanics/human/recruitment.js'
// Shared by the in-browser solver and the offline command-line adapter.
import {createRig, version, validate, depth} from './solver.js'
import {defaultStrength} from './capacity.js'
import {demandFor} from './effort.js'
let rig
function points(p,phase){
  rig??=createRig()
  const {S,E,W,G}=rig.solve(p,phase,true).r
  return [S,E,W,G].map(({x,y,z})=>[y,-z,-x])
}
export function queries(raw,steps,frame){
  const p=validate({version,parameters:raw})
  if(Object.keys(p.r).some(k=>p.r[k]!==p.l[k])||p.r.up!==4||p.r.lift||p.r.shrug)
    throw Error('需要双侧对称，默认肩胛上回旋及上提')
  const demand=demandFor(p,raw.solverSide,raw.workingStrength)
  demand.matchLoad=canMatch({...p.effort,mode:raw.mode},raw.workingStrength??defaultStrength,defaultStrength)
  const zero=structuredClone(p)
  for(const s of ['l','r'])Object.assign(zero[s],{travel:0,retract:0})
  const neutralBottom=points(zero,.51)
  function at(u){
    const phase=u===0?.51:.56+.44*u
    const target={phase,retract:p.r.retract-p.r.travel*(1-depth(phase)),
      elevation_shift:-5,points:points(p,phase)}
    return {demand,target,neutral:points(zero,phase),neutralBottom}
  }
  const t=frame/240
  const current=frame===undefined?undefined:at(Math.max(0,1-t/.46,(t-.56)/.44))
  return {current,queries:Array.from({length:steps+1},(_,i)=>at(i/steps))}
}
