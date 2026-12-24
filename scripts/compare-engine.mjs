// Run each tree in a fresh process. Hash complete public frames, including missing values.
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {gunzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import {deepStrictEqual} from 'node:assert'
const [, ,dir,file,mode]=process.argv
if(!file)throw Error('Usage: node scripts/compare-engine.mjs ROOT MANIFEST [--record]')
const local=f=>resolve(dir,f)
const get=f=>import(pathToFileURL(local('src/'+f)))
const {connectInverse}=await get('simulation/inverse.js')
const {sequence}=await get('simulation/motor-cycle.js')
const bytes=gunzipSync(readFileSync(['clarabel','opensim'].map(d=>local('vendor/'+d+'/clarabel.wasm.gz')).find(existsSync)))
connectInverse(bytes)
const all={}
let total=0,fields=0
const expected=mode==='--record'?null:JSON.parse(readFileSync(file,'utf8'))
for(const id of ['bench','squat','deadlift','sumo-deadlift']){
 const motion=(await get('motions/'+id+'/index.js')).default
 const model=motion.createModel(),p=motion.makePreset(motion.initial)
 model.local?.connect(()=>{},bytes)
 const options=id.includes('deadlift')?{kg:180,power:1.8,gripLimit:1000}:{}
 for(const type of ['static','normal','event']){
  const frames=type==='static'?Array.from({length:101},(_,i)=>model.solve(p,i/100,{inverse:true})):sequence(model,id,p,options,type==='event')
  const key=id+'/'+type
  const hashes=all[key]=[]
  let closed=0,numbers=0
  for(const f of frames){
   const b=f.simulation.motor
   if(b?.unmet<=.1)closed++
   const str=JSON.stringify(f,(k,v)=>{
    if(k==='ms')return '@timing'
    if(typeof v==='undefined')return '@undefined'
    if(typeof v==='number'){
     numbers++
     if(!Number.isFinite(v))return '@'+v
     if(Object.is(v,-0))return '@-0'
    }
    return v
   })
   const digest=createHash('sha256').update(str).digest('hex')
   if(expected&&expected[key]?.[hashes.length]!==digest)throw Error('Frame mismatch '+key+' '+hashes.length)
   hashes.push(digest)
  }
  if(hashes.length!==101)throw Error(key)
  total+=hashes.length
  fields+=numbers
  console.log(key,hashes.length,numbers,type==='static'?'n/a':closed)
 }
}
if(expected)deepStrictEqual(all,expected)
else writeFileSync(file,JSON.stringify(all,null,1)+'\n',{flag:'wx'})
console.log({frames:total,numericFields:fields})
