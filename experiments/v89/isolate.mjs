// Diagnostic only. Withhold one feedback path at a time for the full trial,
// so changes to activation and fatigue history propagate to later frames.
import {registerHooks} from 'node:module'
const mode=process.argv[2]
const edits={
 hands:['simulation/trial.js','if(gap(b)>.01)','if(false)'],
 passive:['human/motor-limbs.js','armBlock.reserveN=capsuleReserve(socketFrame)','armBlock.reserveN=0'],
 ribs:['human/section-load.js','stiffness:n*secant','stiffness:1'],
}
if(!edits[mode])throw Error('choose hands, passive or ribs')
const [file,source,next]=edits[mode]
let applied=false
registerHooks({load(url,ctx,load){
 const r=load(url,ctx)
 if(url.endsWith(file)){
  const s=Buffer.from(r.source).toString()
  if(!s.includes(source))throw Error(file)
  applied=true
  return {...r,source:s.replace(source,next)}
 }
 return r
}})
process.argv.splice(2,1)
await import('../v79/record.mjs')
if(!applied)throw Error('missing intervention')
