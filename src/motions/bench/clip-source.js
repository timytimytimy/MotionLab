import {localReader} from '../../simulation/local-reader.js'
import {changed,demandFor} from './effort.js'
const config={
  steps:128, stride:16, atol:[...Array(33).fill(8),.75,.4,50],
  grid:Array.from({length:241},(_,j)=>128*Math.min(1,Math.max(0,1-j/240/.46,(j/240-.56)/.44)))
}
import {fallbackFrames,exactFallback} from './fallback.js'
import examples from './verified-clips.json' with {type:'json'}
import {maxima,regions,total,sample} from './tension.js'

const fields=['palm','lift','up','shrug','flare','travel','retract']
const key=p=>[p.grip,p.touch,p.stop,+p.follow,p.anchor,...fields.map(k=>p.r[k])].join(',')
const stored=new Map(examples.map(({parameters,frames})=>[key(parameters),frames]))

export function benchSource({draw,signal,playing}){
  const url=globalThis.motionLabSolvers?.bench
  const local=url&&localReader({url,config,draw,signal,playing})
  function read(p,pose,kg,level,shift,strength,role='current',side='r'){
    const experiment=changed(p.effort)
    const e=p.effort
    const custom=!!p.offsetM||strength!==2.5||experiment&&(
      e.left!==50||e.spread!==0||e.capacity<100&&(e.side==='both'||e.side===side))
    const id=key(p)+(p.offsetM?'|offset='+p.offsetM:'')+(e?.fixedCapacity?'|fixed':'')+(custom?'|'+JSON.stringify(demandFor(p,side,strength)):'')
    const supported=kg===100 && level===2 && shift===-5 &&
      fields.every(k=>p.r[k]===p.l[k]) && p.r.up===4 && !p.r.lift && !p.r.shrug
    const legacy=()=>({...sample(p,pose,kg,level,shift,strength),legacyTable:true})
    if(!supported){
      stop(role)
      return experiment?{error:'发力实验需对称姿态、默认上回旋与上提、默认约束'}:{...legacy(),unverified:true}
    }
    const index=Math.round(pose.t*240)
    let result=local?.at(id,custom||experiment?{...p,solverSide:side,workingStrength:strength}:p,pose.t,role)
    if(!result||result.failed){
      if(experiment)return {error:"发力实验需本机求解，请检查浏览器支持",failed:true}
      if(custom)return {...legacy(),unverified:true}
      const frames=stored.get(id)??fallbackFrames(p)
      if(!frames)return {...legacy(),unverified:true}
      result={row:frames[index],unverified:!stored.has(id)&&!exactFallback(p)}
    }else if(!result.done&&!result.direct&&stored.has(id)){
      result={row:stored.get(id)[index],preparing:true,progress:result.progress}
    }else if(result.pending){
      return {error:result.loading?'正在加载本机求解器…':
        result.progress?'本机补算曲线 · '+result.progress+' 个姿态':'本机求解中…',pending:true}
    }
    if(!result.row)return {error:'当前姿态无可行解',unreachable:true}
    const values=result.row.slice(0,33), elbowNm=result.row[33]
    const sums=regions.map(([,ids])=>total(values,ids))
    return {values,sums,unverified:!!result.unverified,lowerMm:result.row[34],elbowNm,reactionN:result.row[35],strength,
      ratios:sums.map((v,i)=>maxima[i]>=.01?v/maxima[i]:0),
      extensionNm:Math.max(0,-elbowNm),interpolated:!result.direct,mirrored:pose.t<.46,
      solveMs:result.ms,samples:result.progress,refining:result.local&&!result.done,
      preparing:result.preparing,source:result.local?'opensim-wasm':'opensim-clip'}
  }
  function stop(role){local?.stop(role)}
  return {read,stop,get revision(){return local?.revision??0}}
}
