// A deliberately synthetic two-link body in SI. No anatomical atlas,
// simulation backend or runtime dependencies are needed.
import {pathAt,inertialPart} from '../../packages/engine/index.js'
const vector=(angle,length)=>[length*Math.cos(angle),length*Math.sin(angle),0]
const shift=(a,b)=>a.map((v,i)=>v+b[i])
const rotation=a=>[0,0,Math.sin(a/2),Math.cos(a/2)]
export function example(q=[.2,-.25],scale=1){
 const link=(name,m,a,x)=>inertialPart(name,m*scale**3,x,rotation(a),[.02,.04,.04].map(r=>r*scale))
 const [u,v]=q,elbow=vector(u,.1*scale)
 const path=pathAt(([a,b])=>({
  points:[[-.2*scale,.03*scale,0],shift(vector(a,.1*scale),vector(a+b,.11*scale))],
  wraps:[{radius:.06*scale,center:[0,0,0]}]
 }),q)
 return {segments:[link('proximal',1,u,vector(u,.05*scale)),
  link('distal',.6,u+v,shift(elbow,vector(u+v,.055*scale)))],path}
}
