// Headless symmetric, unloaded subset of the editor's squat geometry.
// xyz in metres (left, up, forward). No grip, bar position or prescribed torque.
import {bodyProfile as standardMass} from '../../src/biomechanics/human/mass.js'
import {physics} from '../../src/biomechanics/human/physical.js'
import {personalBody} from '../../src/human/personal.js'
import {bodyProfile} from '../../src/human/body.js'
import {geometry,position,symmetricLegs,rad} from '../../src/motions/squat/geometry.js'
import {pathToFileURL} from 'node:url'
import {writeFileSync,readFileSync} from 'node:fs'

const body=bodyProfile()
const {thigh,shin,arm}=body.dimensions
const hip=body.nodes.find(b=>b.name==='thigh_l').translation[0]
export function person(profile){
 const b=personalBody({thigh:profile.femur,shin:profile.tibia,torso:profile.torso,hip:profile.hip})
 const {scale,mass,extrapolated}=b.personal
 const halfHip=b.nodes.find(n=>n.name==='thigh_l').translation[0]
 const torso=b.axes.neck_01.position[1]-b.axes.thigh_l.position[1]
 return {engine:'src/human/personal.js',inputs:b.personal.profile,scale,mass,extrapolated,
  actual:{femur:b.dimensions.thigh,tibia:b.dimensions.shin,hipWidth:2*halfHip,hipToNeck:torso},
  dims:{thigh:b.dimensions.thigh,shin:b.dimensions.shin,halfHip,torsoScale:scale.torso}}
}
function dimensions(profile){
 if(profile.dims)return profile.dims
 return {thigh:thigh*(profile.femur??1),shin:shin*(profile.tibia??1),
   halfHip:hip*(profile.hip??1),torsoScale:profile.torso??1}
}
export function legs(width,toeDeg,beta,tilt,profile={}){
 const dims=dimensions(profile)
 const {kneeX:x,kneeY:y,kneeZ:z,ankleY,leg}=symmetricLegs(dims,width/2,toeDeg*rad,beta.sweep,tilt)
 return [[dims.halfHip,y+leg*Math.cos(beta.angle),z-leg*Math.sin(beta.angle)],
         [x,y,z],[width/2,ankleY,0]]
}

// Solve unloaded pitch first. Use the editor's two-link reprojection,
// support polygon and segment masses with an explicit zero external load.
export function unloaded(width,toe,f,style,pitchDelta=0,arc=94,profile={},inward=0){
 const mass=profile.mass??standardMass
 const sweep=Math.sin(f*Math.PI/2)
 const tilt=rad*(4+(style-4)*sweep)
 const angle=rad*arc*f
 const [H,K,A]=legs(width,toe,{sweep,angle},tilt,profile)
 const torso=dimensions(profile).torsoScale
 const first=(mass.pelvis+mass.trunk+mass.arms)*H[2]+2*(
   mass.foot*(A[2]+.06*Math.cos(toe*rad))
   +mass.shin*(.55*K[2]+.45*A[2])+mass.patella*K[2]
   +mass.thigh*(.6*H[2]+.4*K[2]))
 const pitch=Math.asin((.045*mass.kg-first)/((.32*mass.trunk+.504*mass.arms)*torso))+pitchDelta*rad*sweep
 if(!Number.isFinite(pitch))return null
 const t=.46*Math.acos(1-2*f)/Math.PI
 const response={pitch,thigh:angle,shin:tilt}
 const direction=position(0,Math.cos(pitch),Math.sin(pitch))
 const hand=position(0,H[1]-arm,H[2]).addScaledVector(direction,.504*torso)
 const g=geometry({stance:width*100,toe,shift:0,shin:style,response,inward},t,dimensions(profile),
    {massKg:0,hand,torsoScale:torso,profile:mass,unloadedReference:true})
 if(g.contact.carried!==0||g.contact.plateN!==0)throw Error("unexpected load")
 const leg=g.legs.l
 const height=g.contact.body.reduce((sum,[kg,p])=>sum+kg*p.y,0)/g.contact.bodyKg
 if(!Number.isFinite(height))return null
 return {H:leg.H.toArray(),K:leg.K.toArray(),A:leg.A.toArray(),pitch:g.pitch,height,
    copZ:leg.cop.z,share:leg.share,kneeDeg:leg.kneeAngle,
    lateralDeg:Math.asin((leg.K.x-leg.H.x)/dimensions(profile).thigh)/rad}
}
function envelope(clips){
 return {schema:1,source:'web-symmetric-unloaded',barKg:0,axes:'left up forward',copTarget_m:.045,
  model:physics.revision,engine:'src/motions/squat/geometry.js',units:'m rad kg, durations in centiseconds',clips}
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
 return envelope(clips)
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
export function personalized(c){
 const subject=person(c.profile)
 const frames=[]
 for(let i=0;i<=160;i++){
  const frame=unloaded(c.mm/1000,c.toe,i/160,c.style,c.tilt,120,subject,c.inward)
  if(!frame)break
  frames.push(frame)
 }
 return {...c,subject,frames}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 if(process.argv.includes('--design')){
  const spec=envelope([])
  const c=JSON.parse(readFileSync(process.argv[4],'utf8'))
  writeFileSync(process.argv[2],JSON.stringify({...spec,clips:[personalized(c)]}),{flag:'wx'})
 }else if(process.argv.includes('--balance')){
  const spec=templates(120)
  for(const mm of [400,520,280]){
   const clip=spec.clips.find(c=>c.mm===mm&&c.toe===30&&c.style===39)
   const clips=[{...clip,down:92,up:114,hold:0}]
   writeFileSync(process.argv[2]+'/'+mm+'.json',JSON.stringify({...spec,clips}),{flag:'wx'})
  }
 }else writeFileSync(process.argv[2],JSON.stringify(process.argv.includes('--factorial')?factorial():templates(process.argv.includes("--deep")?120:94)),{flag:'wx'})
}
