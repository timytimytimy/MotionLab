import bytes from './series-bytes.js'

// The engine has no anatomical identifiers. Curves and SI geometry come
// from the compiled human. Inverting tendon force recovers activation.
export function seriesKernel(tendon,active,passive,velocity){
 if(velocity.length!==1001||tendon.length!==1501||active.length!==301||passive.length!==40||passive.some(a=>a.length!==301))throw RangeError('curve dimensions')
 const module=new WebAssembly.Module(Uint8Array.from(atob(bytes),c=>c.charCodeAt(0)))
 const w=new WebAssembly.Instance(module).exports
 const table=new Float64Array(w.memory.buffer,w.tables(),1501+301*41+1001)
 table.set(tendon);table.set(active,1501)
 passive.forEach((v,i)=>table.set(v,1501+301*(1+i)))
 table.set(velocity,1501+301*41)
 const values=new Float64Array(w.memory.buffer,w.output(),6)
 return function tissue(index,L,slack,opt,alpha,min,f0,structural=f0,passiveRef=structural){
  if(!(index>=0&&index<40&&Number.isInteger(index)&&L>0&&opt>0&&slack>0&&f0>=0&&structural>0&&passiveRef>=0&&min>Math.sin(alpha)))throw RangeError('muscle geometry')
  const h=Math.sin(alpha)
  const force=(a,last,dt)=>structural*w.solve(index,L,slack,opt,h,min,a*f0/structural,last??0,last==null?0:dt,passiveRef/structural)
  const idle=force(0),full=force(1)
  if(!(full+1e-6>=idle&&Number.isFinite(full)))throw Error('muscle equilibrium')
  function read(F,availability=1,last,dt){
   w.recover(index,L,slack,opt,h,min,F/structural,last??0,last==null?0:dt,passiveRef/structural)
   const [strain,normalized,active,passive,cos,rate]=values
   const passiveN=structural*passive
   const a=active*f0*availability>1e-9?Math.max(0,Math.min(1,(F-passiveN)/(f0*active*availability))):0
   const errorN=F-passiveN-f0*active*a*availability
   return {velocity:rate*10*opt,f0,forceN:F,passiveN,activeN:F-passiveN,activation:a,strain,extension:strain*slack,
    normalized,fiber:opt*normalized,pennation:Math.acos(cos),errorN,
    slackM:Math.max(0,slack+opt*normalized*cos-L),outside:Math.abs(rate)>1||normalized>3||strain>.15}
  }
  return {idle,full,force,read}
 }
}
