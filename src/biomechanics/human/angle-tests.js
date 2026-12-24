import {calibration} from './strength.js'
import {backReference} from './axial.js'
import {sample} from './column.js'
import column from './column.json' with {type:'json'}

// Independent dynamometry only. No target trajectory, load or motion name.
const protocols={hip:[[0,120],[0,140]],back:[[-4,36],[0,18]]}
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
  const hip=name==='hip'?calibration(person,controls.capacityMode).hipMVC:null
  const size=person.scale.torso
  const functions=rows.map(([x,y])=>{
   if(hip)return hip.posture(x,y)
   const Nm=backTest(x,y,size)
   return u=>u*Nm
  })
  const errors=u=>functions.map((fn,i)=>fn(u)-rows[i][2])
  const loss=u=>errors(u).reduce((a,v)=>a+v*v,0)
  let lo=0,hi=1
  while(hi<16&&functions.some((fn,i)=>fn(hi)<rows[i][2]))hi*=2
  if(functions.some((fn,i)=>fn(hi)<rows[i][2]))throw RangeError('测力值超出可辨识范围')
  for(let i=0;i<48;i++){
   const a=(2*lo+hi)/3,b=(lo+2*hi)/3
   if(loss(a)<loss(b))hi=b
   else lo=a
  }
  const u=(lo+hi)/2
  const value=hip?hip.torque(u):u*backReference*size
  if(!(value>0&&value<=2500))throw RangeError('标定超出参考范围')
  if(hip)hip.fit(value)
  values[name+'MVC']=value
  reports[name]={value,errors:errors(u),rmse:Math.sqrt(loss(u)/rows.length)}
 }
 return {values,reports}
}
