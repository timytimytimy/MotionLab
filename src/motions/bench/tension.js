import atlas from './heat.json' with {type:'json'}
import {readAtlas,solutionAt} from './strength-atlas.js'
import {strengths,capacities,minimumRatio} from './capacity.js'
import {depth} from './solver.js'

// The two male releases have identical bind transforms, hand anchors and
// segment dimensions. Other bodies need explicit validation before reuse.
const sampledBodies=new Set(['human-muscle-rig@1.0.0','human-muscle-rig@1.1.0'])
export const supportsTension=bodyId=>sampledBodies.has(bodyId)

// An anatomical region can cover multiple bundles or multiple display meshes.
// The colour represents the sum of active tensions for this region, per side.
export const regions=[
  ['胸大肌 · 锁骨束',[17],['pectoralis_major_clavicular']],
  ['胸大肌 · 胸肋部',[18,19],['pectoralis_major_sternocostal','pectoralis_major_abdominal']],
  ['胸小肌',[23],['pectoralis_minor']],
  ['三角肌 · 前束',[11],['deltoid_anterior']],
  ['三角肌 · 中束',[13],['deltoid_lateral']],
  ['三角肌 · 后束',[12],['deltoid_posterior']],
  ['肱三头肌 · 长头',[30],['triceps_long']],
  ['前锯肌',[4,5,6],['serratus_anterior']],
  ['菱形肌',[7,8],['rhomboids']],
  ['斜方肌 · 上部',[1,3],['trapezius_upper']],
  ['斜方肌 · 中部',[0],['trapezius_middle']],
  ['斜方肌 · 下部',[2],['trapezius_lower']],
  ['肩胛提肌',[9],['levator_scapulae']],
  ['冈上肌',[28,29],['supraspinatus']],
  ['冈下肌',[21,22],['infraspinatus']],
  ['肩胛下肌',[25,26,27],['subscapularis']],
  ['小圆肌',[24],['teres_minor']],
  ['大圆肌',[20],['teres_major']],
  ['喙肱肌',[10],['coracobrachialis']],
  ['背阔肌',[14,15,16],['latissimus_dorsi']],
  ['肱二头肌 · 长头',[31],['biceps_brachii_long']],
  ['肱二头肌 · 短头',[32],['biceps_brachii_short']],
]
export const bundleNames=atlas.labels
export const cellRegion=Object.fromEntries(regions.flatMap(([,_,cells],i)=>cells.map(c=>[c,i])))
export const total=(values,ids)=>ids.reduce((a,i)=>a+values[i],0)

const phases=[51,62,66,72,78,82,86,90,93,96,98,100]
const depths=phases.map(t=>depth(t/100))
const angles=[-10,-7.5,-5,-2.5,0,2.5,5,7.5,10]
const coarse=[-10,-5,0,5,10]
const mass=[16,32,40,60,80,100,120]
export const tensionMassSupported=kg=>kg>=mass[0]&&kg<=mass.at(-1)
const grip=[46,48,60,68,76,84], flare=[35,55,65,75,80]
const dims=[grip,flare,[0,19,35],[9,16,23],[0,7,15]]
const lookup=new Map()
export const maxima=regions.map(()=>0)

export let maxExtension=0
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
// Grip and flare share a grid. Each remaining axis has only a separate
// sweep through the reference pose. Suggest a return path without changing p.
function missingCombination(p){
  const arm=[],extra=[]
  if(p.grip!==76)arm.push('掌心握距')
  if(p.r.flare!==75)arm.push('开肘偏好')
  if(p.r.palm!==19)extra.push(['腕背伸','19°'])
  if(p.touch!==9)extra.push(['基准落点','9 cm'])
  if(p.stop!==0)extra.push(['底部抬高','0 cm'])
  const names=arm.concat(extra.map(([label])=>label)).join('、')
  const restore=extra.slice(arm.length?0:1).map(([label,value])=>label+' '+value)
  return {combination:true,error:names+'的组合暂无张力数据。可恢复'+restore.join('、')+'。'}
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
  if(other>1||other&&arm)return missingCombination(p)
  if((other||arm)&&shift!==-5)return {error:'扩展动作仅覆盖实验偏移 −5°'}
  const original=strength===1&&kg<=40
  if(!original&&(other||arm)&&level!==2)return {error:'该姿势的力量实验仅支持默认稳定约束'}
  const r=pose.r.retract
  if(r< -10-1e-7||r>10+1e-7)return {error:'当前后缩超出 ±10°'}
  const target=[p.grip,a.flare,a.palm,p.touch,p.stop]
  const axes=dims.map((xs,i)=>bracket(xs,target[i]))
  axes.push([[shift+5,1]],bracket(mass,kg),[[level,1]],bracket(depths,pose.k,phases))
  if(axes.some(xs=>!xs.length))return {error:'超出采样范围'}
  const result=new Float64Array(33),coords=[]
  let hits=0,lowerMm=0,elbowNm=0,required=0,peakLow=1,peakHigh=0,complete=true,limited=false
  function visit(i,weight){
    if(i===axes.length){
      // The reference column has denser retraction samples.
      const core=coords[0]===76&&coords[1]===75&&coords[2]===19&&coords[3]===9&&!coords[4]
      const rs=bracket(core?angles:coarse,r)
      if(!rs.length)return false
      for(const [v,w] of rs){
        const key=coords.join(',')+','+(v*2+20)
        const record=solved.get(key)
        if(record)required=Math.max(required,record.need)
        else complete=false
        const solvedPoint=solutionAt(record,strength)
        if(solvedPoint){
          const activation=solvedPoint.peak/strength
          peakLow=Math.min(peakLow,activation)
          peakHigh=Math.max(peakHigh,activation)
        }
        const row=original?lookup.get(key):solvedPoint?.row
        if(!row){
          if(record&&record.need>strength){limited=true;continue}
          return false
        }
        hits++
        lowerMm+=weight*w*row[33]
        elbowNm+=weight*w*row[34]
        for(let j=0;j<33;j++)result[j]+=weight*w*row[j]
      }
      return true
    }
    for(const [value,w] of axes[i]){
      coords.push(value)
      if(!visit(i+1,weight*w))return false
      coords.pop()
    }
    return true
  }
  if(!visit(0,1))return {error:pose.k<depth(.90)+1e-6?'近锁定段无解':'该帧缺少可行解'}
  if(limited){
    const min=minimumRatio(required)
    return {error:min?'本帧力量不足，请调至 '+min+'× 或更高':'本帧所需力量超过 2×',required,strength,limited}
  }
  const sums=regions.map(([,ids])=>total(result,ids))
  return {values:result,sums,lowerMm,elbowNm,strength,peaks:complete&&peakLow<=peakHigh?[peakLow,peakHigh]:null,required:complete?required:null,extensionNm:Math.max(0,-elbowNm),ratios:sums.map((v,i)=>maxima[i]>=.01?v/maxima[i]:0),
    interpolated:hits>1, mirrored:pose.t<.46}
}
