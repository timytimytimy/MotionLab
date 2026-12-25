import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
for(const id of ['deadlift','sumo-deadlift']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 const model=m.createModel(),p=m.makePreset('standard')
 model.local.connect(()=>{},bytes)
 for(const mode of [0,1,2,3]){
  const o={column:true,kg:180,collapse:mode!==0,loss:mode===1?0:65,power:1.8,gripLimit:1000,compensate:mode!==3}
  for(let i=0;i<=100;i++){
   const f=model.solve(p,i/100,o),leg=f.simulation.recruitment.l,k=leg.pull,d=k.all[1],e=k.event
   const g=model.resolve(p,i/100,o)
   const q=k.all
   console.log(JSON.stringify({id,mode,i,t:i/25,p:g.spine.pelvis,pitch:g.pitch,L:k.lumbarDeg,T:k.thoracicDeg,bar:g.bar.z-g.hip.z,arm:g.contact.body[2][1].z-g.hip.z,ay:g.contact.body[2][1].y-g.hip.y,by:g.bar.y-g.hip.y,hip:g.hip.z,hy:g.hip.y,kg:g.contact.carried,P:k.air.pressure,I:d.inertia,cap:k.backCap,hipM:-f.metrics.l.demand[0],web:d.compression,webM:d.moment,webS:d.shear,scaled:k.scaled,drive:k.drive,front:d.stress.front,rear:d.stress.rear,grav:d.gravityMoment,wall:e?.wall,min:k.minPower,err:k.residual,shoulder:f.shoulders.l[2]-g.hip.z,limited:k.limitedBack,bad:k.unbalanced,engine:k.engine,M:q.map(x=>x.moment),C:q.map(x=>x.compression),S:q.map(x=>x.shear),core:d.stress.nucleus,peak:k.peakGroup,contact:f.simulation.support.residual.balanced,missing:leg.sums.filter(x=>!Number.isFinite(x)).length}))
  }
 }
}
