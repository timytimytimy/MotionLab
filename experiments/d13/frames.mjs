import {gunzipSync} from 'node:zlib'
import {readFileSync,writeFileSync} from 'node:fs'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const profiles={base:{},long:{height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03},short:{height:1.63,kg:66,thigh:.95,shin:1.04,torso:1.04,upper:.97,lower:1.04,hip:.97,shoulder:.97},forearm:{lower:1.04},wide:{hip:1.08,shoulder:1.07,upper:.96,lower:.97}}
for(const id of process.argv.slice(3).length?process.argv.slice(3):['squat','bench','deadlift','sumo-deadlift','elbow-demo']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 for(const [key,p] of Object.entries(profiles)){
 try{
 const trial=recordTrial(m,m.makePreset(m.initial),p,id==='elbow-demo'?5:100)
 const rows=[...analyzeTrial(m,trial)].map((f,i)=>{
 const b=f.simulation.motor
 if(process.env.VERIFY){
  if(!b||!(b.unmet<=.1)||b.l.limited.length||b.r?.limited.length||
     b.ledger.some(x=>!(Math.abs(x.error)<=.1)))throw Error('recruitment or domain '+i)
  const inv=f.simulation.inverse
  if(inv.grip&&(!inv.residual.balanced||!inv.grip.residual.balanced||
    inv.contacts.some(({forceN:[x,y,z]})=>!(Math.abs(x)+Math.abs(z)<=.5*y+1e-5))))
    throw Error('contact '+i)
 }
 if(!b)return {i,error:f.error}
 const bad=b.ledger.filter(a=>Math.abs(a.error)>.1).map(a=>[a.axis,+a.target.toFixed(2),+a.error.toFixed(2)]).sort((a,b)=>Math.abs(b[2])-Math.abs(a[2]))
 return {i,angle:f.angle,elbow:f.angle==null?undefined:b.ledger[0].terms.slice(0,3).map(x=>[x.length,x.arm]),pair:f.simulation.inverse.paired,q:f.personalQ,scale:f.personal.scale,limited:b.l.limited,bad,unmet:b.unmet,
 moments:b.ledger.map(a=>[a.axis,a.target,a.error]),inv:f.simulation.inverse.rows,forces:b.forces,ids:b.state.ids,a:b.state.a,contact:f.simulation.inverse.contacts,
 angles:f.columnPose,joints:Object.fromEntries(Object.entries(f.joints).slice(0,14).map(([k,v])=>[k,v.world]))}
 })
 const failures=rows.filter(x=>x.bad?.length)
 console.log(id,key,'failed',rows.filter(x=>x.error).length,'gap',failures.length, [...new Set(failures.flatMap(x=>x.bad.map(a=>a[0])))].join(','),Math.max(...rows.map(x=>x.unmet??0)).toFixed(1),[...new Set(rows.flatMap(x=>x.limited))].join(','),[0,1,2,3].map(j=>Math.max(...rows.map(x=>x.q?.l[j]??0)).toFixed(1)).join(','))
 if(id==='squat'&&key==='base')console.log(failures.map(x=>[x.i,x.bad[0]].join(' ')).join('\n'))
 writeFileSync(process.argv[2]+'/'+id+'-'+key+'.json',JSON.stringify(rows))
 }catch(e){console.error(id,key,e.message);process.exitCode=1}
 }
}
