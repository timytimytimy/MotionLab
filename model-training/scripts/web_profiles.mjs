// Web kinematics and measurements only. No physical excitation labels here.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {personalized,unloaded} from './web_squat.mjs'

export function atDepth(clip,mm){
 const frames=clip.frames,y=frames[0].height
 const idx=frames.findIndex(row=>(y-row.height)*1000>=mm)
 if(idx<0)return null
 if(!idx)return frames[0]
 let a=(idx-1)/160,b=idx/160,pose
 for(let i=0;i<32;i++){
  const u=(a+b)/2
  pose=unloaded(clip.mm/1000,clip.toe,u,clip.style,clip.tilt,120,clip.subject,clip.inward)
  if((y-pose.height)*1000<mm)a=u
  else b=u
 }
 return pose
}

export function fullCycle(c){
 if(!atDepth(c,c.goal))return null
 if(c.frames.some((p,i)=>i>0&&p.height>=c.frames[i-1].height))return null
 const frames=[]
 for(let t=0;t<=c.down+c.hold+c.up;t++){
  const f=Math.min(1,t/c.down,(c.down+c.hold+c.up-t)/c.up)
  const target=c.goal*f**3*(10-15*f+6*f*f)
  const p=atDepth(c,target)
  if(!p)throw Error('no target at '+t)
  frames.push([t,...p.H,...p.K,...p.A,p.pitch,p.height,p.lateralDeg,p.kneeDeg])
 }
 const {frames:_,...profile}=c
 return {kind:'web-motion-reference',dt:.01,axes:'left up forward',units:'m, rad except Deg columns',
   profile,columns:['step','hx','hy','hz','kx','ky','kz','ax','ay','az','pitch','comHeight','lateralDeg','kneeDeg'],frames}
}

function measures(c,tag){
 const {actual,extrapolated,inputs}=c.subject
 const pose=atDepth(c,c.goal)
 const mm=m=>+(m*1000).toFixed(3)
 return [tag,mm(inputs.height),mm(actual.hipToNeck),mm(actual.femur),mm(actual.tibia),mm(actual.hipWidth),
 c.mm,c.toe,c.inward,c.goal,pose?.lateralDeg.toFixed(3)??'',pose?.kneeDeg.toFixed(3)??'',
 c.down,c.hold,c.up,c.arms,Number(extrapolated),pose?'reference':'out_of_range']
}
export function matched(){
 const rows=[]
 for(const [name,femur,torso] of [['long_femur',1.04,.96],['neutral',1,1],['long_torso',.96,1.04]]){
  for(const [mm,toe,inward] of [[400,30,0],[400,30,12],[280,15,0],[520,30,0]]){
   const c=personalized({mm,toe,inward,style:39,tilt:0,arms:'lift',down:92,hold:0,up:114,
    goal:380,hip_prior:[0,0],profile:{femur,tibia:1,hip:1,torso}})
   rows.push([name,c])
  }
 }
 return rows
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 const root=process.argv[2],out=join(root,'matched')
 mkdirSync(out,{recursive:true})
 const clips=[]
 const rows=[['编号','身高mm','髋至颈mm','股骨mm','小腿mm','双髋中心距mm','站距mm','足外转度','膝内移参数度','目标下降mm','目标处大腿外展几何角度','目标处屈膝度','下降cs','停顿cs','起身cs','手臂偏好','超出Web缩放验证范围','参考可达性']]
 for(const [tag,c] of matched()){
  const id=[tag,c.mm,c.toe,c.inward].join('-')
  const spec=JSON.parse(readFileSync(join(root,'0','clip.json')))
  writeFileSync(join(out,id+'.json'),JSON.stringify({...spec,clips:[c]}))
  rows.push(measures(c,id))
  const cycle=fullCycle(c);if(cycle)clips.push({id,...cycle})
 }
 const count=Number(process.argv[3]??80)
 for(let i=0;i<count;i++){
  const spec=JSON.parse(readFileSync(join(root,String(i),'clip.json')))
  const c=spec.clips[0]
  if(c.subject?.engine!=='src/human/personal.js')throw Error('missing personalized Web skeleton')
  rows.push(measures(c,'sample-'+i))
  const cycle=fullCycle(c);if(cycle)clips.push({id:'sample-'+i,...cycle})
 }
 writeFileSync(join(root,'cycles.jsonl'),clips.map(r=>JSON.stringify(r)).join('\n')+'\n')
 console.log('complete reference cycles',clips.length,'frames',clips.reduce((n,c)=>n+c.frames.length,0))
 writeFileSync(join(root,'profiles.csv'),'\uFEFF'+rows.map(row=>row.join(',')).join('\n')+'\n')
}
