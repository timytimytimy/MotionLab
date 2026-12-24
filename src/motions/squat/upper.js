import spec from '../../biomechanics/human/trunk-groups.json' with {type:'json'}
import table from './upper.json' with {type:'json'}
import {bundles,groups} from '../../families/lower-body/recruit.js'
export const upper=spec.map(([label,id,n],i)=>({label,id,meshes:[id],indices:[bundles.length+i],names:n}))
export const regions=[['躯干 · 腰腹',0,5],['肩胛 · 上背',5,12],['肩部 · 肩袖',12,20],['上臂 · 胸部',20,28]].map(([label,a,b])=>({label,keys:upper.slice(a,b).map(g=>g.id),preview:1}))
function sample(rows,q){
 if(!rows||q<rows[0][0]-1e-5||q>rows.at(-1)[0]+1e-5)return null
 const i=rows.findIndex(x=>x[0]>=q)
 if(i<=0)return rows[i===0?0:rows.length-1].slice(1)
 const a=rows[i-1],b=rows[i],u=(q-a[0])/(b[0]-a[0])
 return a.slice(1).map((v,j)=>v+u*(b[j+1]-v))
}
export function attach(r,p,q,{pressure=12,hand=0,coupling,power=1,fixedCapacity=false,backLimit=100}={},local){
 const live=!p.shift&&local?.read(p,q,pressure,hand,coupling,fixedCapacity?power:1)
 const unavailable=coupling&&!live
 const core=unavailable?null:live?live.core:!p.shift?sample(table.paths[p.rack+pressure],q):null
 const arm=unavailable?null:live?live.arm:!p.shift&&p.grip===(p.rack==='high'?76:82)?sample(table.arms[p.rack+hand],q):null
 const values=upper.map((_,i)=>i<5?core?.[i]??null:arm?.[i-5]??null)
 const backCap=power*backLimit/100
 const over=fixedCapacity&&live?.drive>backCap+1e-7
 return {...r,backDrive:live?.drive,backCap,over,armStats:live?.armStats,controls:live?.controls,link:live?.link,upperSource:p.shift?"横移未建模":unavailable?"联合模式需站点求解及对称姿态":live?.source??"离线插值",upperPending:live?.pending,upperError:live?.error,upperForces:values,sums:[...(r.sums??Array(groups.length).fill(null)),...values],mf:core?.[5],hasArm:!!arm}
}
