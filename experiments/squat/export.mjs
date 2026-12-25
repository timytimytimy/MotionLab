// Run with the MotionLab repository root as the argument (8228a12).
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
const {default:m}=await import(pathToFileURL(resolve(process.argv[2],'src/motions/squat/index.js')))
const model=m.createModel(), out={}
for(const key of ['high','low']){
 const params=m.makePreset(key),frames=[]
 for(let i=0;i<=100;i++){
  const t=i/100,g=model.geometry(params,t),u=model.measure(params,t)
  frames.push({s:t*m.duration,pitch:u.pitch,x:g.bar.z-g.hip.z,y:g.bar.y-g.hip.y,hip:u.l.hipAngle,knee:u.l.kneeAngle,
    ankle:u.l.shinAngle,hipNm:u.l.hip,kneeNm:u.l.knee,ankleNm:u.l.ankle})
 }
 out[key]={params,frames}
}
console.log(JSON.stringify(out,null,1))
