// Headless symmetric, unloaded subset of the editor's squat geometry.
// xyz in metres (left, up, forward). No grip, bar position or prescribed torque.
import {bodyProfile as mass} from '../../src/biomechanics/human/mass.js'
import {physics} from '../../src/biomechanics/human/physical.js'
import body from '../../assets/body.json' with {type:'json'}
import {pathToFileURL} from 'node:url'
import {writeFileSync} from 'node:fs'

const offset=name=>body.nodes.find(b=>b.name===name).translation
const thigh=Math.hypot(...offset('shin_l')), shin=Math.hypot(...offset('foot_l'))
const hip=offset('thigh_l')[0], rad=Math.PI/180
const arm=Math.hypot(...offset('forearm_l'))+
 Math.hypot(...offset('radius_l').map((v,i)=>v+offset('hand_l')[i]))

// Same symmetric bone construction as src/motions/squat/geometry.js, before
// its rack placement and two-link reprojection. No frontal knee override.
export function legs(width,toeDeg,beta,tilt){
 const toe=toeDeg*rad,a=width/2,travel=shin*Math.sin(tilt)
 const kx=a-(a-hip)*shin/(shin+thigh)*(1-beta.sweep)+travel*Math.sin(toe)
 const kz=travel*Math.cos(toe),ky=physics.ankle+Math.sqrt(shin**2-(kx-a)**2-kz**2)
 const length=Math.sqrt(thigh**2-(kx-hip)**2)
 return [[hip,ky+length*Math.cos(beta.angle),kz-length*Math.sin(beta.angle)],
         [kx,ky,kz],[a,physics.ankle,0]]
}

function unloaded(width,toe,f,style,pitchDelta=0,arc=94){
 const sweep=Math.sin(f*Math.PI/2)
 const [H,K,A]=legs(width,toe,{sweep,angle:rad*arc*f},rad*(4+(style-4)*sweep))
 // Match the editor's reduced body masses. Arms hang vertically from shoulders.
 const base=axis=> (mass.pelvis+mass.trunk+mass.arms)*H[axis]+2*(
   mass.foot*(A[axis]+(axis===2 ? .06*Math.cos(toe*rad):0))
   +mass.shin*(.55*K[axis]+.45*A[axis])+mass.patella*K[axis]
   +mass.thigh*(.6*H[axis]+.4*K[axis]))
 const lever=.32*mass.trunk+.504*mass.arms
 const cop=.045
 if(cop>physics.toe*Math.cos(toe*rad)||cop<physics.heel*Math.cos(toe*rad))throw Error('foot')
 const pitch=Math.asin((cop*mass.kg-base(2))/lever)+pitchDelta*rad*sweep
 const height=(base(1)+lever*Math.cos(pitch)-mass.arms*.45*arm)/mass.kg
 if(!Number.isFinite(height))return null
 return {H,K,A,pitch,height}
}

export function templates(arc=94){
 const clips=[]
 for(const [mm,toe] of [[280,15],[280,30],[400,15],[400,30],[520,15],...(arc>94?[[520,30]]:[])]){
  for(const [j,style] of [31,33,35,37,39].entries()){
   const frames=[]
   for(let i=0;i<=160;i++){
    const frame=unloaded(mm/1000,toe,i/160,style,0,arc)
    if(!frame)break
    frames.push(frame)
   }
   clips.push({mm,toe,style,down:99+5*j,hold:10+2*j,up:105-4*j,frames})
  }
 }
 return {schema:1,source:'web-symmetric-unloaded',barKg:0,axes:'left up forward',cop_m:.045,
  model:physics.revision,units:'m rad kg, durations in centiseconds',clips}
}
// Separate technique from time. The pitch offset is a kinematic prior only.
export function factorial(){
 const spec=templates()
 spec.clips=[]
 for(const [mm,toe] of [[280,15],[280,30],[400,15],[400,30],[520,15]]){
  for(const tilt of [-4,4]){
   const frames=[]
   for(let i=0;i<=160;i++){
    const frame=unloaded(mm/1000,toe,i/160,35,tilt)
    if(!frame)break
    frames.push(frame)
   }
   for(const [pace,down,hold,up] of [['quick',54,6,56],['slow',109,14,97]]){
    spec.clips.push({mm,toe,style:35,down,hold,up,frames,
      variant:(tilt>0?'forward':'upright')+'-'+pace,tilt})
   }
  }
 }
 return spec
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 if(process.argv.includes('--balance')){
  const spec=templates(120)
  for(const mm of [400,520,280]){
   const clip=spec.clips.find(c=>c.mm===mm&&c.toe===30&&c.style===39)
   const clips=[{...clip,down:92,up:114,hold:0}]
   writeFileSync(process.argv[2]+'/'+mm+'.json',JSON.stringify({...spec,clips}),{flag:'wx'})
  }
 }else writeFileSync(process.argv[2],JSON.stringify(process.argv.includes('--factorial')?factorial():templates(process.argv.includes("--deep")?120:94)),{flag:'wx'})
}
