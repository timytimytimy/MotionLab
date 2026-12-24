import {connectInverse} from '../../src/simulation/inverse.js'
import {sequence} from '../../src/simulation/motor-cycle.js'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
connectInverse(bytes)
for(const id of ['bench','squat','deadlift','sumo-deadlift']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default,a=m.createModel(),p=m.makePreset(m.initial)
 const o=id.includes('deadlift')?{kg:180,power:1.8,gripLimit:1000}:{}
 for(const event of process.env.QUICK?[true]:[true,false]){
  let i=0
  const start=performance.now()
  const audit=[]
  if(process.env.AUDIT)o.audit=x=>{if([0,5,20,50,55,74,90].includes(i))audit.push(x)}
  if(process.env.NO_FATIGUE)o.fatigue=false
  for(const f of sequence(a,id,p,o,event)){
   const d=f.simulation.inverse,b=f.simulation.motor
   console.log(JSON.stringify({id,i,event,audit:audit.splice(0),grip:d.grip.contacts,closure:d.closure,gripError:d.grip.residual,residual:d.residual,y:f.equipment.bar.position[1],fy:d.aggregate.forceN[1],bar:d.needs.at(-1).forceN[1],w:d.needs.map(r=>[...r.coupleNm,...r.forceN]),rows:d.rows,plate:d.plate.forceN[1],b}))
   i++
  }
  console.error(id,event,Math.round(performance.now()-start))
 }
}
