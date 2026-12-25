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
