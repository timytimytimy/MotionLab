import data from './geometry.json' with {type:'json'}
import atlas from './physiology.json' with {type:'json'}
import {span,routedSpan} from '../../../../packages/engine/paths.js'
import {add,sub,mul,unit,dot} from '../../../../packages/engine/motor.js'
if(data.sha!==atlas.sha256)throw Error('肌肉路径版本不一致')
// In the reference right femur the patellar tendon passes anteriorly.
// Continue the gluteal wraps on the same side as the reference range.
// The shortest arc can jump through the pelvis at large flexion.
const windings={KnExt_at_fem_r:-1,KnExtVL_at_fem_r:-1,Gmax1_at_pelvis_r:1,Gmax2_at_pelvis_r:1,Gmax3_at_pelvis_r:1}
// Let the moving contact on the brim cylinder replace the fixed second
// guide. Keeping both can make the tendon fold back past its own guide.
const routesByBone=Object.entries(data.paths).map(([name,[nodes,objects]])=>{
 const brim=objects.some(k=>k.endsWith('_at_brim_r'))
 if(brim&&(nodes[1][0]!=='pelvis'||nodes[2][0]!=='femur_r'))throw Error('brim topology')
 return [name,brim?nodes.filter((_,i)=>i!==1):nodes,objects]
})
// Posterior ischial tendons cannot pass through the proximal femur.
// The ischial adductor uses the fitted femoral head radius. Lateral
// motion remains free, and its load is carried on the femoral body.
const ischial=new Set(['bflh','semimem','semiten','addmagIsch'])
// Medial view of the posterior adductor magnus mesh (experiments/v91).
// The deep tendon centre sits half a thickness above that bed. The
// superficial conjoint tendon clears the full deep tendon. The two
// proximal thicknesses use the lower ends of ultrasound ranges in m.
const posteriorBed=.0438,deep=.005,conjoint=.004
function clearance(name,s){
 if(name==='addmagIsch')return .02303131741*s.thigh
 return (posteriorBed+(name==='semimem'?deep/2:deep+conjoint/2))*s.hip
}
const rad=Math.PI/180
const zero=[0,0,0]
const factor={pelvis:'hip',femur_r:'thigh',tibia_r:'shin',patella_r:'shin',calcn_r:'h',toes_r:'h'}
const vector=(T,v)=>T.map(row=>row[0]*v[0]+row[1]*v[1]+row[2]*v[2])
// Interpolate rigid frame transforms, never forces or moment arms.
function interpolate(samples,angle){
 const i=Math.max(1,Math.min(samples.length-3,Math.floor(angle)))
 const u=angle-i,a=-u*(1-u)*(2-u)/6,b=(u+1)*(1-u)*(2-u)/2,c=(u+1)*u*(2-u)/2,d=-(u+1)*u*(1-u)/6
 return samples[i].map((_,j)=>a*samples[i-1][j]+b*samples[i][j]+c*samples[i+1][j]+d*samples[i+2][j])
}
function frames(q,s){
 const [x,y,k,a]=q
 const cx=Math.cos(x),sx=Math.sin(x),cy=Math.cos(y),sy=Math.sin(y)
 const pelvis=[[cx,sx,0],[-cy*sx,cy*cx,sy],[sy*sx,-sy*cx,cy]]
 const frame={pelvis:p=>vector(pelvis,add(p,mul(data.hip,s.hip))),femur_r:p=>p}
 function bind(name,parent,v,j,left){
  const offset=[j,j+5,j+10]
  const translation=offset.map(i=>left*v[i+3]+(s.shin-left)*v[i+4])
  frame[name]=p=>frame[parent](offset.map((i,t)=>translation[t]+v[i]*p[0]+v[i+1]*p[1]+v[i+2]*p[2]))
 }
 const knee=interpolate(data.knee,k/rad),ankle=interpolate(data.ankle,a/rad+20)
 bind('tibia_r','femur_r',knee,0,s.thigh)
 bind('patella_r','femur_r',knee,15,s.thigh)
 bind('calcn_r','tibia_r',ankle,0,s.h)
 bind('toes_r','tibia_r',ankle,15,s.h)
 return frame
}
const levels={pelvis:0,femur_r:1,patella_r:2,tibia_r:2,calcn_r:3,toes_r:3}
// Sum the pulls on the distal free body. Internal spans cancel, including
// the two tangencies of any wrap carried by that same body.
function directions(nodes,points,wraps,pieces){
 const cuts={},contacts=[]
 for(const [i,piece] of pieces.entries()){
  let start=points[i],level=levels[nodes[i][0]]
  function edge(end,bone){
   const next=levels[bone]
   if(next!==level){
    const t=unit(sub(start,end))
    for(let k=Math.min(level,next);k<Math.max(level,next);k++){
     cuts[k]=add(cuts[k]??zero,t,Math.sign(next-level))
    }
   }
   level=next
  }
  piece.hits?.forEach((hit,j)=>{
   if(!hit)return
   const {bone,key}=wraps[j]
   edge(hit.start,bone)
   const exit=piece.hits.slice(j+1).find(Boolean)?.start??points[i+1]
   contacts.push({key,start:hit.start,end:hit.end,perN:add(unit(sub(start,hit.start)),unit(sub(exit,hit.end)))})
   start=hit.end
  })
  edge(points[i+1],nodes[i+1][0])
 }
 return {cuts,contacts}
}
export function landmarks(name,s){
 const nodes=data.paths[name][0]
 return [nodes[0],nodes.at(-1)].map(([bone,...r])=>[bone,...mul(r,s[factor[bone]])])
}
function routes(q,s,details=false,axis){
 const frame=frames(q,s)
 const result={}
 for(const [name,nodes,objects] of routesByBone){
  if(axis!=null&&!data.paths[name][2].includes(axis))continue
  const points=nodes.map(([b,x,y,z])=>frame[b](mul([x,y,z],s[factor[b]])))
  const pieces=points.slice(1).map((p,i)=>span(points[i],p))
  let branch='',settled=true
  const wraps=objects.map(key=>{
   const {bone,p,axis,r,height}=data.wraps[key],scale=s[factor[bone]],T=frame[bone]
   return {key,bone,center:T(mul(p,scale)),axis:unit(sub(T(axis),T(zero))),radius:r*scale,
    height:height*scale,winding:windings[key]??0}
  }).reverse()
  if(ischial.has(name))wraps.unshift({key:'femoral_head',bone:'femur_r',center:zero,
   axis:[0,0,1],radius:clearance(name,s),height:Infinity,winding:1,continuous:true})
  if(wraps.length)for(let i=0;i<pieces.length;i++){
   if(nodes[i][0]===nodes[i+1][0])continue
   const piece=routedSpan(points[i],points[i+1],wraps)
   settled&&=piece.settled
   piece.hits.forEach((v,j)=>{if(v)branch+=i+'/'+j+'/'+v.winding})
   pieces[i]=piece
  }
  result[name]={settled,length:pieces.reduce((v,p)=>v+p.length,0),branch}
  if(axis===2&&nodes.at(-2)[0]==='patella_r')result[name].tuberosity=points.at(-1)
  if(details)Object.assign(result[name],{points,pull:pieces.at(-1).pull},directions(nodes,points,wraps,pieces))
 }
 return result
}
export function geometry(q,s){
 const x=q.map(a=>a*rad),h=1e-5
 const native=routes(x,s,true)
 for(const path of Object.values(native))path.arms=[0,0,0,0]
 for(let j=0;j<4;j++){
  const at=t=>routes(x.map((v,i)=>i===j?v+t:v),s,false,j)
  const lo=at(-h),hi=at(h)
  for(const [name,path] of Object.entries(native)){
   if(!data.paths[name][2].includes(j))continue
   path.arms[j]=(lo[name].length-hi[name].length)/(2*h)
   if(lo[name].tuberosity){
    const velocity=mul(sub(hi[name].tuberosity,lo[name].tuberosity),.5/h)
    path.tibialArm=dot(velocity,unit(sub(path.points.at(-2),path.points.at(-1))))
   }
   if(hi[name].branch!==lo[name].branch){
    const left=(lo[name].length-path.length)/h,right=(path.length-hi[name].length)/h
    ;(path.sided??={})[j]=[left,right]
    path.arms[j]=path.branch===lo[name].branch?left:right
    path.seam=true
   }
  }
 }
 return native
}
