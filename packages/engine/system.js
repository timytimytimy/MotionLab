import {dot} from './motor.js'

// Linearized series elasticity at fixed musculotendon length. k_f projects
// fibre stiffness onto the tendon axis. Passive preload is already present
// in the rigid atlas. Only the incremental active force changes here.
export function series([f0,slack,opt,alpha],scale=1,strain=.04,slope=1){
 if(!(f0>0&&slack>=0&&opt>0&&scale>0&&strain>=0&&slope>=0))throw RangeError('tendon')
 const compliance=slack*strain/(f0*scale)
 const stiffness=slope*f0*scale*Math.cos(alpha)**2/opt
 return {compliance,stiffness,gain:1/(1+compliance*stiffness)}
}

// One column per physical path. Multiple blocks may reference a shared
// path via the same id, with identical capacity, passive load and history.
export function solveSystem(blocks,motor,prev,dt,options={}){
 const target=blocks.flatMap(b=>b.target),ids=[],index=new Map(),initial=[]
 const problem={target,arms:[],caps:[],region:[],passive:[],cost:[],floor:[]}
 let offset=0
 const tissues=[]
 const maps=blocks.map(b=>{
  if(b.ids.length!==b.caps.length||new Set(b.ids).size!==b.ids.length)throw RangeError('path ids')
  const rows=b.ids.map((id,i)=>{
   const c=b.caps[i],v={caps:c,passive:b.passive?.[i]??0,cost:b.cost?.[i]??(c||1),
    floor:b.floor?.[i]??0,region:Array.isArray(b.region)?b.region[i]:b.region??'other'}
   if(!Number.isFinite(c)||c<0||b.arms[i].length!==b.target.length)throw RangeError(id)
   if(!index.has(id)){
    tissues.push(b.tissues?.[i]);index.set(id,ids.length);ids.push(id);initial.push(b.initial??0)
    problem.arms.push(target.map(()=>0))
    for(const k of Object.keys(v))problem[k].push(v[k])
   }
   const j=index.get(id)
   for(const k of Object.keys(v))if(problem[k][j]!==v[k])throw RangeError('inconsistent path '+id)
   b.arms[i].forEach((a,k)=>problem.arms[j][offset+k]=a)
   return j
  })
  const start=offset
  offset+=b.target.length
  return {rows,start}
 })
 if(prev&&prev.ids.join('|')!==ids.join('|'))throw RangeError('history topology')
 if(tissues.some(Boolean))problem.tissues=tissues
 // One lower activation bound per path, even if it crosses several axes.
 const axes=blocks.flatMap(b=>b.axes)
 const protectedRows=blocks.flatMap(b=>b.axes.map(k=>!!b.protectedAxes?.includes(k)))
 if(options.project)problem.contacts=blocks.flatMap((b,i)=>b.contact?
  [{rows:maps[i].rows,start:maps[i].start,count:b.target.length,projection:b.contact,reserveN:b.reserveN}]:[])
 if(options.project)problem.bearings=blocks.flatMap((b,i)=>
  (b.bearings??[]).map((r,j)=>({...r,rows:maps[i].rows,axis:maps[i].start+j})))
 problem.transfer=blocks.find(b=>b.transfer)?.transfer
 if(blocks.some(b=>b.maxDrive)){
  problem.maxDrive=ids.map(()=>1)
  blocks.forEach((b,k)=>b.maxDrive?.forEach((a,i)=>{
   const j=maps[k].rows[i]
   problem.maxDrive[j]=Math.min(problem.maxDrive[j],a)
  }))
 }
 const drive=options.drive
 if(drive?.minimum){
  const selected=axes.map(k=>k===drive.axis||k.endsWith('.'+drive.axis))
  problem.minDrive=problem.arms.map(a=>a.some((r,j)=>selected[j]&&r!==0)?drive.minimum:0)
 }
 const res=motor(problem,prev,dt,{...options,protectedRows,initialFatigue:initial,exactRates:true})
 const ledger=[],extensions=[],parts=blocks.map((b,k)=>{
  const {rows,start}=maps[k]
  const project=a=>rows.map(i=>a[i])
  const forces=project(res.forces),error=res.error.slice(start,start+b.target.length)
  const transfer=b.transfer?res.transfer:null
  const offsets=b.target.map((_,i)=>res.offsets?.[start+i]??0)
  const tissue=b.tissues?project(res.tissue):undefined
  const passive=tissue?tissue.map(x=>x.passiveN):project(problem.passive)
  for(const [i,t] of b.target.entries()){
   const arms=b.arms.map(a=>a[i])
   const terms=arms.flatMap((r,j)=>r?[{id:b.ids[j],length:b.pathLengths?.[j],arm:r,active:r*(forces[j]-passive[j]),passive:r*passive[j]}]:[])
   const preload=dot(arms,passive),muscle=dot(arms,forces)-preload
   ledger.push({axis:b.axes[i],target:t-offsets[i]+(transfer?.[i]?.[2]??0),bearingNm:offsets[i],preload,muscle,error:error[i],terms})
  }
  tissue?.forEach((v,i)=>extensions.push({id:b.ids[i],m:v.extension,strain:v.strain}))
  b.elastic?.forEach((v,i)=>extensions.push({id:b.ids[i],m:(forces[i]-passive[i])*v.compliance,gain:v.gain}))
  return {forces,tissue,error,offsets,transfer,a:project(res.a),fatigue:project(res.fatigue),unmet:Math.max(...error.map(Math.abs)),
   state:{a:project(res.state.a),fatigue:project(res.state.fatigue)}}
 })
 const floorGap=Math.max(0,...problem.floor.map((v,i)=>v+problem.passive[i]-res.forces[i]))
 const driveGap=problem.minDrive?Math.max(0,...problem.minDrive.map((v,i)=>v-res.a[i])):0
 return {driveGap,actuators:{caps:problem.caps,passive:problem.passive,range:res.range},parts,ledger,extensions,floorGap,forces:res.forces,state:{ids,regions:problem.region,...res.state}}
}

// An explicit unloaded interval between trials. Keep recovery separate
// from loaded movement, including a motionless hold with active muscles.
export function recover(state,seconds,rates,multipliers={}){
 if(!Number.isFinite(seconds)||seconds<0)throw RangeError('rest duration')
 return {...state,a:state.a.map(x=>x*Math.exp(-seconds/.06)),fatigue:state.fatigue.map((x,i)=>{
  const region=state.regions[i]
  return x*Math.exp(-seconds*rates[region][1]*(multipliers[region]??1))
 })}
}
