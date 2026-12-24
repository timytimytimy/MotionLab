import {recruitStatic} from './static-recruit.js'

export function recruitmentStats(activation,count=activation.length){
 const a=activation.slice(0,count)
 return {peak:Math.max(0,...a),effort:a.reduce((sum,v)=>sum+v*v,0)}
}

// Signed generalized demands, positive tensile forces. Passive forces carry
// load before active recruitment. No reserve moment is introduced on failure.
export function recruitMuscles({arms,capacity,passive,demand,q,match=false,optimizer=recruitStatic}){
 const r=optimizer(arms,capacity,passive,demand,match,q)
 if(!r.y)return {...r,capacity,passive}
 const residual=demand.map((v,j)=>v-arms.reduce((n,a,i)=>n+a[j]*(r.y[i]+passive[i]),0))
 if(!residual.every(v=>Number.isFinite(v)&&Math.abs(v)<1e-5)||
    !r.x.every(v=>Number.isFinite(v)&&v>=-1e-6&&(match||v<=1.000001)))return {error:'replay'}
 return {...r,capacity,passive,residual,stats:recruitmentStats(r.x),reserveNm:0}
}
