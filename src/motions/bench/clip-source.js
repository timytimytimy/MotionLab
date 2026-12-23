import {localReader} from '../../simulation/local-reader.js'
const config={
  steps:128, stride:16, atol:[...Array(33).fill(8),.75,.4,50],
  grid:Array.from({length:241},(_,j)=>128*Math.min(1,Math.max(0,1-j/240/.46,(j/240-.56)/.44)))
}
import {fallbackFrames} from './fallback.js'
import examples from './verified-clips.json' with {type:'json'}
import {maxima,regions,total,sample} from './tension.js'

const fields=['palm','lift','up','shrug','flare','travel','retract']
const key=p=>[p.grip,p.touch,p.stop,+p.follow,p.anchor,...fields.map(k=>p.r[k])].join(',')
const stored=new Map(examples.map(({parameters,frames})=>[key(parameters),frames]))

export function benchSource({draw,signal,playing}){
  const url=globalThis.motionLabSolvers?.bench
  const local=url&&localReader({url,config,draw,signal,playing})
  function read(p,pose,kg,level,shift,strength,role='current'){
    const id=key(p)
    const supported=kg===100 && strength===2.5 && level===2 && shift===-5 &&
      fields.every(k=>p.r[k]===p.l[k]) && p.r.up===4 && !p.r.lift && !p.r.shrug
    const legacy=()=>({...sample(p,pose,kg,level,shift,strength),legacyTable:true})
    if(!supported){
      stop(role)
      return legacy()
    }
    const index=Math.round(pose.t*240)
    let result=local?.at(id,p,pose.t,role)
    if(!result||result.failed){
      const frames=stored.get(id)??fallbackFrames(p)
      if(!frames)return legacy()
      result={row:frames[index]}
    }else if(!result.done&&!result.direct&&stored.has(id)){
      result={row:stored.get(id)[index],preparing:true,progress:result.progress}
    }else if(result.pending){
      return {error:result.loading?'正在加载本机求解器…':
        result.progress?'本机补算曲线 · '+result.progress+' 个姿态':'本机求解中…',pending:true}
    }
    if(!result.row)return {error:'当前姿态无可行解',unreachable:true}
    const values=result.row.slice(0,33), elbowNm=result.row[33]
    const sums=regions.map(([,ids])=>total(values,ids))
    return {values,sums,lowerMm:result.row[34],elbowNm,reactionN:result.row[35],strength,
      ratios:sums.map((v,i)=>maxima[i]>=.01?v/maxima[i]:0),
      extensionNm:Math.max(0,-elbowNm),interpolated:!result.direct,mirrored:pose.t<.46,
      solveMs:result.ms,samples:result.progress,refining:result.local&&!result.done,
      preparing:result.preparing,source:result.local?'opensim-wasm':'opensim-clip'}
  }
  function stop(role){local?.stop(role)}
  return {read,stop,get revision(){return local?.revision??0}}
}
