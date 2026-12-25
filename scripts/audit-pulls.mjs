// Compare published raw values AND the subset on the original clock.
// Do not compare counts on different grids as an accuracy metric.
import {readdirSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {indexAt,gapEvents,samples} from '../src/easy/data.js'

const dir=process.argv[2]??'dist/client'
function reversals(values,times,groups){
 const events=[]
 for(let i=1;i<values.length-1;i++)for(let j=1;j<values[i].length;j++){
  const v=values[i][j],a=v-values[i-1][j],b=v-values[i+1][j]
  if(a*b>0&&Math.min(Math.abs(a),Math.abs(b))>100){
   events.push({seconds:times[i],column:j,muscle:groups[(j-1)%groups.length][0],
    forceN:[values[i-1][j],v,values[i+1][j]]})
  }
 }
 return events
}
for(const motion of ['deadlift','sumo-deadlift']){
 const files=readdirSync(dir).filter(x=>x==='easy-'+motion+'.json'||x.startsWith('easy-'+motion+'-')&&x.endsWith('.json'))
 assert.equal(files.length,1,motion)
 const scenes=JSON.parse(readFileSync(dir+'/'+files[0]))
 let count=0,common=0,full=0,failed=0
 for(const [key,r] of Object.entries(scenes)){
  const {values,groups}=r
  assert.equal(r.seconds,4)
  const input=Array.from({length:samples},(_,i)=>i/(samples-1))
  const times=input.map(t=>t*r.seconds)
  const subset=input.map(t=>{
   const index=indexAt(r,t)
   assert.ok(Math.abs(Math.round(index)-index)<1e-8)
   return values[Math.round(index)]
  })
  assert.ok(values.every(row=>row?.every(Number.isFinite)))
  count+=values.length
  common+=reversals(subset,times,groups).length
  const out=reversals(values,r.times??times,groups)
  full+=out.length
  failed+=values.filter(x=>!x[0]).length
  if(process.argv.includes('--detail')&&(out.length||r.gaps))
   console.log(JSON.stringify({motion,key,reversals:out,gaps:gapEvents(r)}))
 }
 console.log(JSON.stringify({motion,scenes:Object.keys(scenes).length,count,common,full,failed}))
}

// Independently of the hosted table, replay the generator with an unbroken
// L4 history. Compare at physical times, never by row index. --uniform
// also checks the later transition through the former cervical stop.
if(process.argv.includes('--liftoff')){
 const {gunzipSync}=await import('node:zlib')
 const {connectInverse}=await import('../src/biomechanics/human/inverse.js')
 const {recordTrial,analyzeTrial}=await import('../src/simulation/trial.js')
 const {cases,parameters}=await import('../src/easy/scenarios.js')
 const {default:pull}=await import('../src/motions/deadlift/index.js')
 connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
 function inspect(scene,count,contactHz,end){
  const p=parameters(pull,cases(pull.id).find(s=>s.id===scene))
  const t=recordTrial(pull,p,{},100,count,{},{retime:false,contactHz})
  let worst=null,at200ms=null,globalPeak=null
  for(const f of analyzeTrial(pull,t,{level:4,joint:true})){
   if(f.seconds>end+1e-9)break
   assert.ok(!f.error,f.error)
   const {inverse:d,motor:b}=f.simulation
   const hip=b.ledger.find(h=>h.axis==='l.hip')
   const {min,span}=b.actuators.range
   let lower=0,upper=0
   for(const {id,arm} of hip.terms){
    const j=b.state.ids.indexOf(id)
    assert.ok(j>=0)
    lower+=min[j]*arm+Math.min(0,span[j]*arm)
    upper+=min[j]*arm+Math.max(0,span[j]*arm)
   }
   const row={time:f.seconds,barN:d.needs.find(x=>x.id==='bar').forceN[1],plateN:d.plate.forceN[1],
    targetNm:hip.target,reachableNm:[lower,upper],gapNm:Math.abs(hip.error),cause:b.diagnosis?.cause}
   if(!globalPeak||globalPeak.gapNm<b.unmet){
    const largest=b.ledger.reduce((a,v)=>Math.abs(v.error)>Math.abs(a.error)?v:a)
    globalPeak={time:f.seconds,axis:largest.axis,gapNm:b.unmet}
   }
   if(Math.abs(f.seconds-.2)<1e-9)at200ms=row
   if(!worst||worst.gapNm<row.gapNm)worst=row
  }
  console.log(JSON.stringify({scene,count,contactHz,end,at200ms,worstHip:worst,globalPeak}))
 }
 for(const scene of ['base','posteriorTilt','rise']){
  for(const hz of [120,240])inspect(scene,samples,hz,.2)
 }
 if(process.argv.includes('--uniform')){
  for(const hz of [125,240,400])inspect('base',hz*pull.duration+1,0,.8)
  inspect('rise',400*pull.duration+1,0,.2)
 }
}
