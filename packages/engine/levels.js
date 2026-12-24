// Scheduling and storage only. No human, task, numerical backend or UI dependencies.
export function solvePlan({level=4,joint=true}={}){
 if(!Number.isInteger(level)||level<1||level>4||typeof joint!=='boolean')throw RangeError('求解层级或联合模式无效')
 return Object.freeze({level,joint:level>=3&&joint})
}

// Match complete plain inputs, not a short run label. Even signed zero may
// change atan2. Never retain a caller-owned input as the comparison key.
function equal(a,b){
 if(Object.is(a,b))return true
 if(!a||!b||typeof a!=='object'||typeof b!=='object'||Array.isArray(a)!==Array.isArray(b))return false
 if(Array.isArray(a)&&a.length!==b.length)return false
 const keys=Object.keys(a)
 return keys.length===Object.keys(b).length&&keys.every(k=>Object.hasOwn(b,k)&&equal(a[k],b[k]))
}

// A single trajectory. Keys describe incremental dependencies, in order.
// No partial history is published if the iterator throws, is cancelled or superseded.
export function levelCache(maxFrames=90){
 if(!Number.isSafeInteger(maxFrames)||maxFrames<0)throw RangeError('maxFrames')
 let saved=[],generation=0
 function clear(){saved=[];generation++}
 function begin(keys,count){
  const token=++generation
  let hit=0
  while(hit<keys.length&&saved[hit]&&equal(saved[hit].key,keys[hit]))hit++
  const cacheable=count<=maxFrames
  const next=hit===keys.length?saved.slice():saved.slice(0,hit)
  if(cacheable)for(let k=hit;k<keys.length;k++)next.push({key:structuredClone(keys[k]),values:[]})
  return {
   hit,cacheable,
   get(level,i,compute){
    if(level<=hit)return next[level-1].values[i]
    const value=compute()
    if(cacheable)next[level-1].values[i]=value
    return value
   },
   commit(){if(token===generation)saved=cacheable?next:[]}
  }
 }
 return {clear,begin}
}

// The adapter owns physical quantities and constraints. The engine owns
// evaluation order, checkpoint lifetime and the causal sequence cursor.
export function* solveLevels(cache,plan,keys,count,stages){
 const {level,joint}=plan
 const tx=cache.begin(keys.slice(0,level),count)
 const poses=tx.get(1,0,stages.kinematics)
 const loads=level>=2&&tx.hit<2?stages.stencil(poses):null
 const trace={...plan,reused:tx.hit,cached:tx.cacheable}
 let previous
 for(let i=0;i<count;i++){
  let frame=poses[i].f
  if(level>=2){
   const net=tx.get(2,i,()=>stages.inverse(loads,i))
   if(level===2){
    previous=stages.fixed(net,previous)
    frame=previous.f
   }
   else{
    previous=tx.get(3,i,()=>stages.recruit(net,previous,joint))
    frame=level===4?tx.get(4,i,()=>stages.tissue(previous.f)):previous.f
   }
  }
  const out=stages.output(frame,i,trace)
  yield tx.cacheable?structuredClone(out):out
 }
 tx.commit()
}
