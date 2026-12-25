import {regions,total} from './regions.js'
import {dimensions as dims,phases,retractions} from './grid-spec.js'
import {jointData,jointRecord,jointPeaks} from './joint-atlas.js'
import atlas from './heat.json' with {type:'json'}
import {readAtlas,solutionAt} from './strength-atlas.js'
import {strengths,capacities,minimumRatio,defaultStrength} from './capacity.js'
import {depth} from './solver.js'

// The two male releases have identical bind transforms, hand anchors and
// segment dimensions. Other bodies need explicit validation before reuse.
const sampledBodies=new Set(['human-muscle-rig@1.0.0','human-muscle-rig@1.1.0'])
export const supportsTension=bodyId=>sampledBodies.has(bodyId)

export {regions,total} from './regions.js'
export const bundleNames=atlas.labels
export const cellRegion=Object.fromEntries(regions.flatMap(([,_,cells],i)=>cells.map(c=>[c,i])))
const depths=phases.map(t=>depth(t/100))
const angles=[-10,-7.5,-5,-2.5,0,2.5,5,7.5,10]
const mass=[16,32,40,60,80,100,120]
export const tensionMassSupported=kg=>kg>=mass[0]&&kg<=mass.at(-1)
const lookup=new Map()
export const maxima=jointPeaks.regions.slice()

export let maxExtension=jointPeaks.extension
function unpack(){
  const raw=atob(atlas.data), size=atlas.stride
  if(size!==150)throw Error("张力表版本不匹配")
  if(raw.length!==atlas.count*size)throw Error('张力数据不完整')
  const buf=new ArrayBuffer(size),bytes=new Uint8Array(buf),view=new DataView(buf)
  for(let offset=0;offset<raw.length;offset+=size){
    for(let j=0;j<size;j++)bytes[j]=raw.charCodeAt(offset+j)
    const row=new Float32Array(35)
    for(let i=0;i<35;i++)row[i]=view.getFloat32(10+i*4,true)
    maxExtension=Math.max(maxExtension,-row[34])
    lookup.set(bytes.subarray(0,10).join(','),row)
    for(let i=0;i<regions.length;i++)
      maxima[i]=Math.max(maxima[i],total(row,regions[i][1]))
  }
}
unpack()
const solved=readAtlas(row=>{
  maxExtension=Math.max(maxExtension,-row[34])
  for(let i=0;i<regions.length;i++)maxima[i]=Math.max(maxima[i],total(row,regions[i][1]))
})

// No clamping to a nearby solved pose. Every non-zero interpolation weight
// needs an actual sample, including both ends of the depth interval.
function bracket(values,x,keys=values){
  for(let i=0;i<values.length;i++){
    if(Math.abs(values[i]-x)<1e-7)return [[keys[i],1]]
    if(i && (x-values[i-1])*(x-values[i])<0){
      const u=(x-values[i-1])/(values[i]-values[i-1])
      return [[keys[i-1],1-u],[keys[i],u]]
    }
  }
  return []
}
// A trajectory has 201 frames but only 12 sampled depths. Fold the static
// slider weights once per depth and retraction. Keep the finer reference
// column separate. Never average a strength bound or blend over a missing row.
const strengthForMax=Math.max(...capacities)
const plans=new Map()
function columns(target,kg,level,shift,strength,mixed,original){
  const id=[...target,kg,level,shift,strength,+mixed].join(',')
  if(plans.has(id))return plans.get(id)
  const axes=dims.map((xs,i)=>bracket(xs,target[i]))
  axes.push([[shift+5,1]],bracket(mass,kg),[[level,1]])
  if(axes.some(xs=>!xs.length))return {error:'超出采样范围'}
  if(mixed){
    const issue=jointData.prepare(axes[0],axes[1])
    if(issue)return issue
  }
  const buckets=[[],[]]
  function visit(coords,weight){
    if(coords.length===axes.length){
      const core=coords[0]===76&&coords[1]===75&&coords[2]===19&&coords[3]===9&&!coords[4]
      buckets[+core].push({coords,weight,prefix:coords.join(',')+','})
      return
    }
    for(const [value,w] of axes[coords.length])visit([...coords,value],weight*w)
  }
  visit([],1)
  const groups=[]
  for(const [i,items] of buckets.entries()){
    if(!items.length)continue
    const cache=new Map()
    function get(t,r){
      const index=t*100+r
      if(cache.has(index))return cache.get(index)
      const sum=new Float64Array(35)
      const stats={sum,required:0,low:1,high:0,limited:false,complete:true}
      const suffix=t+','+(r*2+20)
      for(const {coords,weight,prefix} of items){
        const key=prefix+suffix
        const record=solved.get(key)??(mixed&&r%5===0?jointRecord([...coords,t],r):undefined)
        if(record)stats.required=Math.max(stats.required,record.need)
        else stats.complete=false
        const point=solutionAt(record,strength)
        if(point){
          stats.low=Math.min(stats.low,point.peak/strength)
          stats.high=Math.max(stats.high,point.peak/strength)
        }
        const row=original?lookup.get(key):point?.row
        if(!row){
          if(record&&record.need>strength){stats.limited=true;continue}
          cache.set(index,null)
          return null
        }
        for(let j=0;j<35;j++)sum[j]+=weight*row[j]
      }
      cache.set(index,stats)
      return stats
    }
    groups.push({get,core:!!i,size:items.length})
  }
  // Current, baseline and recently edited plans. No raw data retained.
  if(plans.size>=6)plans.delete(plans.keys().next().value)
  plans.set(id,{groups})
  return plans.get(id)
}

export function sample(p,pose,kg,level=2,shift=-5,strength=1){
  const a=p.r
  if(!(kg===100?capacities:strengths).includes(strength))return {error:'模型力量档位无效'}
  if(!tensionMassSupported(kg))return {error:'重量需在 16–120 kg'}
  if(['palm','lift','up','shrug','flare','travel','retract'].some(k=>a[k]!==p.l[k]))
    return {error:'仅支持双侧对称动作'}
  if(a.up!==4||a.lift||a.shrug)return {error:'上回旋需为 4°，上提需为 0°'}
  if(a.palm>35||a.palm!==19&&(!p.follow||p.anchor!==19)||a.palm===19&&p.follow&&p.anchor!==19)
    return {error:'需用联动腕角 0–35°，基准 19°'}
  const other=Number(a.palm!==19)+Number(p.touch!==9)+Number(p.stop!==0)
  const arm=p.grip!==76||a.flare!==75
  // Other loads are kept for regression against historical experiments.
  const joint=kg===100 && level===2 && shift===-5
  if(kg!==100&&(other>1||other&&arm))return {error:'多参数联合估算使用 100 kg 参考重量'}
  if((other||arm)&&shift!==-5)return {error:'扩展动作仅覆盖实验偏移 −5°'}
  const original=strength===1&&kg<=40
  if(!original&&(other||arm)&&level!==2)return {error:'该姿势的力量实验仅支持默认稳定约束'}
  const r=pose.r.retract
  if(r< -20-1e-7||r>10+1e-7)return {error:'当前后缩超出 −20° 至 10°'}
  if(!joint&&r< -10-1e-7)return {error:'前伸超过 10° 需使用 100 kg、默认稳定约束和 −5° 偏移'}
  const target=[p.grip,a.flare,a.palm,p.touch,p.stop]
  const mixed=joint && (other>1||other&&arm||r< -10)
  const plan=columns(target,kg,level,shift,strength,mixed,original)
  if(plan.error)return plan
  const times=bracket(depths,pose.k,phases)
  if(!times.length)return {error:'超出采样范围'}
  const result=new Float64Array(33)
  let hits=0,lowerMm=0,elbowNm=0,required=0,peakLow=1,peakHigh=0,complete=true,limited=false
  for(const {get,core,size} of plan.groups){
    const rs=bracket(core&&r>=-10?angles:retractions,r)
    if(!rs.length)return {error:'超出采样范围'}
    for(const [t,u] of times)for(const [v,w] of rs){
      const cell=get(t,v)
      if(!cell){
        if(joint)return {error:'当前帧或相邻采样点无法匹配求解骨架，张力留空',unreachable:true}
        return {error:pose.k<depth(.90)+1e-6?'近锁定段无解':'该帧缺少可行解'}
      }
      required=Math.max(required,cell.required)
      peakLow=Math.min(peakLow,cell.low)
      peakHigh=Math.max(peakHigh,cell.high)
      limited||=cell.limited
      complete&&=cell.complete
      hits+=size
      lowerMm+=u*w*cell.sum[33]
      elbowNm+=u*w*cell.sum[34]
      for(let j=0;j<33;j++)result[j]+=u*w*cell.sum[j]
    }
  }
  if(limited&&kg===100&&strength>=defaultStrength&&strength<strengthForMax){
    const larger=capacities.filter(x=>x>strength&&x>=required).sort((a,b)=>a-b)[0]??strengthForMax
    const matched=sample(p,pose,kg,level,shift,larger)
    if(!matched.error)return {...matched,strength,matchedStrength:matched.matchedStrength??larger}
  }
  if(limited){
    const min=minimumRatio(required)
    const subject=hits>1?'相邻采样点':'本帧'
    const error=subject+(min?'力量不足，估算需 '+min+'× 或更高':'所需力量超过 2×')
    return {error,required,strength,limited}
  }
  const sums=regions.map(([,ids])=>total(result,ids))
  return {values:result,sums,lowerMm,elbowNm,strength,peaks:complete&&peakLow<=peakHigh?[peakLow,peakHigh]:null,required:complete?required:null,extensionNm:Math.max(0,-elbowNm),ratios:sums.map((v,i)=>maxima[i]>=.01?v/maxima[i]:0),
    interpolated:hits>1, mirrored:pose.t<.46}
}
