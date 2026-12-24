import {staticSolver as legs} from '../../../../packages/optimizer-clarabel/static.js'
import {staticSolver as upper} from '../wasm/static.js'
import {run} from './run.js'
import {estimate} from './frames.js'

export function createTrial(mj,bytes){
 const lower=legs()
 lower.connect(null,bytes)
 const query=upper(bytes)
 return g=>{
  const begin=performance.now()
  const rows=run(mj,g)
  const physics=performance.now()-begin
  const frames=estimate(g,rows,lower.solve,query)
  const muscles=performance.now()-begin-physics
  const held=!g.support&&g.loss?run(mj,g,{active:false,duration:1}):null
  const frozen=held?.every(x=>x.residual.balanced&&x.patches===8)
   ?1000*(held.at(-1).bar[2]-held[0].bar[2]):null
  return {frames,physics,muscles,frozen}
 }
}
