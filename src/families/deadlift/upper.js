import {solveColumn} from '../../biomechanics/human/column.js'
import {canMatch,recruitMuscles} from '../../biomechanics/human/recruitment.js'
import {solveSections} from '../../biomechanics/human/vertebral.js'
import atlas from './pull-atlas.json' with {type:'json'}
import high from './shoulder-high.json' with {type:'json'}
import spec from '../../biomechanics/human/trunk-groups.json' with {type:'json'}
import {bundles,groups,readExtra as readLegs} from '../lower-body/recruit.js'
import {bend} from '../../kinematics/two-link.js'
import {position as V,rad} from '../lower-body/support.js'
import {twoSupports} from '../../biomechanics/human/contacts.js'

const table=[...atlas.table,...high]
const more=[
 ['多裂肌 · 深层组','deep_spinal_muscles'],['腹横肌 · 环向等效','transversus_abdominis'],
 ['肱肌','brachialis'],['肱桡肌','brachioradialis'],['肱三头肌外侧及内侧','triceps_lateral','triceps_medial'],
 ['桡侧腕屈肌','flexor_carpi_radialis'],['尺侧腕屈肌','flexor_carpi_ulnaris'],
 ['桡侧腕伸肌','extensor_carpi_radialis_longus','extensor_carpi_radialis_brevis'],['尺侧腕伸肌','extensor_carpi_ulnaris']]
export const upper=[...spec,...more.map(([label,id])=>[label,id,label])].map(([label,id,names],i)=>({
 label,id,names,indices:[bundles.length+i],meshes:i<28?[id]:more[i-28].slice(1)
}))
const armGroups=spec.slice(5).map(([,,prefix])=>atlas.names.flatMap((name,i)=>prefix.split(' ').some(x=>name.startsWith(x))?[i]:[]))
export function readExtra(doc){
 const {pressure=12,gripLimit=550,column=false,kg=100,collapse=false,onset=.48,loss=65,initial=15,compensate=true}=doc.recruitment??{}
 if(![6,12,16].includes(pressure)||![400,550,700,1000].includes(gripLimit))throw Error('硬拉腹压或单手承重上限无效')
 if(column){
  if(![column,collapse,compensate].every(v=>typeof v==='boolean')||!Number.isInteger(kg)||kg<60||kg>250||
   ![onset,initial,loss].every(Number.isFinite)||onset<.2||onset>1.25||loss<0||loss>95||initial<0||initial>60)throw Error('脊柱实验参数无效')
  return {...readLegs(doc),pressure,gripLimit,column,kg,collapse,onset,initial,loss,compensate}
 }
 if(doc.recruitment?.pressure===undefined&&doc.recruitment?.gripLimit===undefined)return readLegs(doc)
 return {...readLegs(doc),pressure,gripLimit}
}
function lerp(rows,x){
 if(x<0||x>rows.length-1)throw RangeError('硬拉上身超出采样范围')
 const j=Math.min(Math.floor(x),rows.length-2)
 return rows[j].map((v,i)=>v+(rows[j+1][i]-v)*(x-j))
}
// Symmetric double overhand. A lateral shift moves the bar and grips together.
export function handLoads(g,p){
 const {positive,negative}=twoSupports({spanM:p.grip/100,centerM:0,weightN:g.contact.carried*9.81})
 return {l:-positive[1],r:-negative[1]}
}
export function torso(g,options,solver){
 const pressure=g.event?.pressure??options.pressure??12
 const match=canMatch(options),bound=(options.power??1)*(options.backLimit??100)/100*(1-(g.event?.fatigue??0))
 return solver.arm(['spine',!!options.column,g.event,g.particles,g.spread,g.pitch,g.spine.pelvis,g.flex?.lumbar,g.flex?.thoracic,
  g.bar.z-g.hip.z,g.contact.body[2][1].z-g.hip.z,g.contact.carried,pressure,bound,match],
  ()=>(options.column?solveColumn:solveSections)(g,pressure,solver,bound,match))
}
const dot=(a,v)=>a[0]*v.x+a[1]*v.y+a[2]*v.z
function hanging(g,p,d,hand,solve,power,match){
 // Right limb expressed in local OpenSim anterior / superior / right axes.
 const {bar,hip}=g,pitch=g.pitch+(g.flex?.add[5]??0),c=Math.cos(pitch),s=Math.sin(pitch)
 const S=d.shoulder.clone().add(g.flex?.offset??V()).applyAxisAngle(V(1,0,0),g.pitch).add(hip)
 const G=bar.clone().add(V(p.grip/200,0,0)),W=G.clone().sub(d.palm)
 const E=bend(S,W,d.upper,d.lower,S.clone().add(V(.25,0,-1)))
 const local=({x,y,z})=>V(c*z-s*y,c*y+s*z,x)
 const u=local(E.clone().sub(S)).normalize(),down=V(s,-c,0)
 const f=Math.atan2(u.x,-u.y)/rad,a=Math.asin(u.z)/rad
 const x=Math.min(table.length-1,Math.max(0,f/5-1)),j=Math.min(Math.floor(x),table.length-2)
 const limitedArm=f<5||f>table.length*5||a<0||a>30,spread=Math.min(6,Math.max(0,a/5))
 const data=lerp([lerp(table[j],spread),lerp(table[j+1],spread)],x-j)
 const hinge=u.clone().cross(local(W.clone().sub(E))).normalize()
 const moment=(P,mass)=>local(G.clone().sub(P)).cross(down).multiplyScalar(hand+.45*mass*9.81)
 const M=moment(S,3.705),elbow=moment(E,1.65).dot(hinge)
 const load=hand+3.705*9.81
 const scap=[0,6].map(i=>-dot(data.slice(i),down)*load-dot(data.slice(i+3),M))
 const b=[...scap,-M.x,-M.y,-M.z,-elbow]
 const A=atlas.names.map((_,i)=>data.slice(12+7*i,19+7*i))
 for(const r of [.028,.047,-.021])A.push([0,0,0,0,0,r,0])
 const caps=[...atlas.capacity,900,450,1400].map(v=>v*power)
 const recruit=(arms,capacity,demand,q)=>recruitMuscles({arms,capacity,passive:capacity.map(()=>0),demand,match,q,optimizer:solve})
 const run=(rows,rhs)=>recruit(rows,caps,rhs,['pull',f,a,rhs.length])
 // The minimum-norm solution either satisfies the axial support inequality
 // or lies on its boundary. No penalty or artificial muscle preload.
 let r=run(A.map(row=>row.slice(0,6)),b)
 const traction=load*u.dot(down)
 const support=y=>y.reduce((t,v,i)=>t+v*A[i][6],0)
 if(r.y&&support(r.y)<traction-1e-6)r=run(A,[...b,traction])
 const wrist=moment(W,0)
 const wristArms=[[.014,.011],[.015,-.014],[-.012,.013],[-.013,-.012]]
 const wr=recruit(wristArms,[550,650,750,500].map(v=>v*power),
   [-wrist.z,-wrist.dot(V(c,s,0))],['wrist'])
 return {r,wr,limitedArm,shoulder:M.length(),elbow,wrist:wrist.length(),axial:r.y?support(r.y)-traction:null}
}
export function attachUpper(leg,g,p,d,side,options,solver){
 if(options.skipUpper)return leg
 const {gripLimit=550,power=1}=options
 const match=canMatch(options),backCap=power*(options.backLimit??100)/100*(1-(g.event?.fatigue??0))
 const hand=handLoads(g,p)[side],core=torso(g,options,solver)
 const arm=solver.arm([g.pitch,g.flex?.lumbar,g.flex?.thoracic,g.bar.z-g.hip.z,g.bar.y-g.hip.y,p.grip,hand,power,match],
  ()=>hanging(g,p,d,hand,solver.solve,power,match))
 const {r,wr}=arm,raw=r.y
 const coreOk=!core.exceeded
 const trunk=coreOk?core.forces:Array(6).fill(null)
 const values=[...trunk.slice(0,5),...armGroups.map(indices=>raw?indices.reduce((v,i)=>v+raw[i],0):null),
  trunk[5],core.air.active[0]/2,...(raw?.slice(33)??[null,null,null]),...(wr.y??Array(4).fill(null))]
 const gripMargin=gripLimit-hand
 return {...leg,over:!coreOk,upperForces:values,sums:[...(leg.sums??Array(groups.length).fill(null)),...values],
  hasArm:!!raw,upperError:core.unbalanced?'节段力矩未平衡':!coreOk?'躯干超限':r.error?'肩肘无解':wr.error?'腕部无解':null,
  pull:{...core,backCap,...arm,hand,gripMargin,gripOk:gripMargin>=0,adapted:match&&(core.scaled||Math.max(...(r.x??[]),...(wr.x??[]))>1)}}
}
