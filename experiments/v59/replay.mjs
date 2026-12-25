import {connectInverse} from '../../src/simulation/inverse.js'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
connectInverse(bytes)
for(const id of ['bench','squat','deadlift','sumo-deadlift']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default,a=m.createModel(),p=m.makePreset(m.initial)
 a.local?.connect(()=>{},bytes)
 for(const options of id.includes('deadlift')?[{},{column:true,kg:180,power:1.8,gripLimit:1000,collapse:true}]:[{}]){
  const rows=[]
  for(let i=0;i<=100;i++){
   const f=a.solve(p,i/100,{...options,inverse:true}),d=f.simulation.inverse
   if(!d.closure?.balanced||!d.grip.residual.balanced||!d.residual.balanced)throw Error(id+' frame '+i+' '+d.error)
   const vertical=(contacts,k)=>contacts.filter(c=>c.id.startsWith(k)).reduce((n,c)=>n+c.forceN[1],0)
   rows.push({id,i,kg:f.equipment.bar.massKg,t:i/25,y:d.aggregate.forceN[1],z:d.aggregate.forceN[2],bar:d.needs.at(-1).forceN[1],err:d.error,hip:d.rows?.thigh_l.moment,knee:d.rows?.shin_l.moment,low:d.rows?.spine_01.moment,shoulder:d.rows?.upper_arm_l.moment,
    x:d.aggregate.forceN[0],plate:d.plate.forceN[1],back:vertical(d.contacts,'back'),seat:vertical(d.contacts,'pelvis'),
    footL:vertical(d.contacts,'foot-l'),footR:vertical(d.contacts,'foot-r'),handL:vertical(d.grip.contacts,'hand-l'),handR:vertical(d.grip.contacts,'hand-r'),
    barBack:vertical(d.grip.contacts,'back'),extension:d.rows.shin_l.extensionNm,rows:d.rows,
    forceError:d.closure.errorN,momentError:d.closure.errorNm})
  }
  console.error(id,options.kg,rows.filter(x=>x.err).length,rows.find(x=>x.err),Math.min(...rows.map(x=>x.y)),Math.max(...rows.map(x=>x.y)))
  rows.forEach(r=>console.log(JSON.stringify(r)))
 }
}
