import {initSync} from '../../../../vendor/clarabel/clarabel.mjs'
import {prepared} from './prepared.js'
import basis from './basis.json' with {type:'json'}
import spec from '../../bench/wasm/model.json' with {type:'json'}
import groups from '../../../biomechanics/human/trunk-groups.json' with {type:'json'}

// Only the load-independent OpenSim matrices are baked. Solve for the
// current load at full precision, including the shoulder reaction cone.
export function staticSolver(bytes){
 initSync({module:bytes})
 const solver=prepared(basis)
 const armGroups=groups.slice(5).map(([,,names])=>spec.muscles.flatMap((m,i)=>names.split(' ').some(n=>m.startsWith(n))?[i]:[]))
 return function run(p){
  const link=p.coupled?solver.coupled(p):null
  if(link?.error)return {error:link.error}
  const core=link?.core??solver.trunk(p),f=core.forces
  if(link)p={...p,hand:link.load.hand,patch:link.load.back*p.share/2}
  const arm=p.shoulder?solver.arms(p):{}
  return {drive:core.drive,armStats:arm.stats,controls:arm.controls,link:link?{air:link.air,load:link.load}:null,core:f?[f.longissimus+f.iliocostalis,f.ql,f.rectus,f.int_obl,f.ext_obl,f.multifidus]:null,
    arm:arm.y?armGroups.map(g=>g.reduce((a,i)=>a+arm.y[i],0)):null,error:core.error||arm.error}
 }
}
