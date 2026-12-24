import {calibration} from './strength.js'
import {backReference} from './axial.js'
import {sample} from './column.js'
import column from './column.json' with {type:'json'}

// Independent dynamometry only. No target trajectory, load or motion name.
const protocols={knee:[[0,120],[0,140]],hip:[[0,120],[0,140]],back:[[-4,36],[0,18]]}
export function checkTests(data,controls){
 if(!data||typeof data!=='object'||Array.isArray(data)||!Object.keys(data).length)throw Error('缺少测力记录')
 return Object.fromEntries(Object.entries(data).map(([name,rows])=>{
  if(!Object.hasOwn(protocols,name)||!Array.isArray(rows)||rows.length<2||rows.length>12||
     rows.some(r=>!Array.isArray(r)||r.length!==3||!r.every(Number.isFinite)||r[2]<=0||r[2]>2500||
       protocols[name].some(([lo,hi],i)=>r[i]<lo||r[i]>hi))||
     new Set(rows.map(([x,y])=>x+','+y)).size!==rows.length)throw Error('请填 2–12 组不同角度的有效测力记录')
  if(controls[name+'MVC'])throw Error('同一部位请只使用一种测力标定')
  return [name,rows.map(r=>r.slice())]
 }))
}
export function backTest(L,T,size){
 const get=sample({pitch:0,spine:{pelvis:0},flex:{lumbar:L,thoracic:T}})
 return size*column.caps.reduce((sum,c,j)=>{
  const k=102+51*j
  if(column.data[4][k]<=0||![0,1,5].includes(column.groups[j]))return sum
  return sum+c*Math.max(0,get(k))
 },0)
}
// Equal-weight residuals in measured Nm. Estimate a single regional
// parameter from all angles, retaining the curve imposed by anatomy.
export function fitTests(person,controls){
 const values={},reports={}
 for(const [name,rows] of Object.entries(controls.tests??{})){
  const leg=name==='back'?null:calibration(person,controls.capacityMode)[name+'MVC']
  const size=person.scale.torso
  const functions=rows.map(([x,y])=>{
   if(leg)return leg.posture(x,y)
   const Nm=backTest(x,y,size)
   return u=>u*Nm
  })
  const errors=u=>functions.map((fn,i)=>fn(u)-rows[i][2])
  function estimate(omit=-1){
   const subset=functions.flatMap((fn,i)=>i===omit?[]:[u=>fn(u)-rows[i][2]])
   const loss=u=>subset.reduce((a,fn)=>a+fn(u)**2,0)
   let lo=0,hi=1
   while(hi<16&&subset.some(fn=>fn(hi)<0))hi*=2
   if(subset.some(fn=>fn(hi)<0))throw RangeError('测力值超出可辨识范围')
   for(let i=0;i<48;i++){
    const a=(2*lo+hi)/3,b=(lo+2*hi)/3
    if(loss(a)<loss(b))hi=b
    else lo=a
   }
   return (lo+hi)/2
  }
  const u=estimate()
  const value=leg?leg.torque(u):u*backReference*size
  if(!(value>0&&value<=2500))throw RangeError('标定超出参考范围')
  if(leg)leg.fit(value)
  values[name+'MVC']=value
  const rmse=v=>Math.sqrt(v.reduce((a,x)=>a+x*x,0)/v.length)
  const report=reports[name]={value,errors:errors(u),rmse:rmse(errors(u)),orderConflicts:0}
  for(let i=1;i<rows.length;i++)for(let j=0;j<i;j++)
   if((rows[i][2]-rows[j][2])*(functions[i](u)-functions[j](u))<0)report.orderConflicts++
  if(rows.length>=3){
   report.heldOutErrors=functions.map((fn,i)=>fn(estimate(i))-rows[i][2])
   report.heldOutRmse=rmse(report.heldOutErrors)
  }
 }
 return {values,reports}
}
