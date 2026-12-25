import {samples} from './data.js'
import {cases} from './scenarios.js'

// Shared preset data only. Never cache a user's custom trajectory by motion ID.
const cache=new Map(),pending=new Map()
export const cached=id=>cache.get(id)
export const remember=(id,data)=>cache.set(id,data)
export function presetsFor(id){
 if(cache.has(id))return Promise.resolve(cache.get(id))
 const url=globalThis.motionLabEasy?.[id]
 if(!url)return Promise.resolve()
 if(!pending.has(id))pending.set(id,fetch(url).then(async r=>{
  if(!r.ok)return
  const data=await r.json()
  if(!cases(id).every(c=>data[c.id]?.values?.length>=samples))return
  cache.set(id,data)
  return data
 }).catch(()=>undefined).finally(()=>pending.delete(id)))
 return pending.get(id)
}
