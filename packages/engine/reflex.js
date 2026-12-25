// Local muscle-space impedance around one position, without future samples.
// Length perturbation is -R dq. Activation follows the delayed excitation.
// Constant moment arms and a local secant of the force curve limit the domain.
export function reflex(axes,paths,dt,loss,feedback){
 if(!(loss>=0&&loss<=1))throw RangeError('扰动范围')
 const index=new Map(paths.map(({id},i)=>[id,i]))
 const links=paths.map(()=>[])
 axes.forEach(({terms},j)=>terms.forEach(({id,arm})=>links[index.get(id)].push([j,arm])))
 const cells=paths.map(({id,activation:a,force,capacity,passive,fatigue},i)=>{
  const couplings=links[i]
  const scale=Math.hypot(...couplings.map(([,r])=>r))
  const slope=a>1e-5?Math.max(0,force-passive)/a:capacity*(1-fatigue)
  return {a,initial:a,force,couplings,scale,slope,affected:axes.length===1||id.startsWith('spine.')}
 }).filter(x=>x.scale>0)
 const lag=Math.round(.035/dt),history=Array.from({length:lag},()=>new Float64Array(axes.length))
 return (i,q,v)=>{
  const torque=axes.map(row=>row.external)
  const delayed=history[i%lag]
  let force=0
  for(const x of cells){
   let signal=0
   if(feedback)for(const [j,r] of x.couplings)signal+=r*delayed[j]
   const limit=x.affected&&i*dt>=.1?1-loss:1
   const goal=limit*Math.min(1,Math.max(0,x.initial*(1+signal/x.scale)))
   const t=goal>x.a?.01*(.5+1.5*x.a):.04/(.5+1.5*x.a)
   x.a+=(goal-x.a)*(1-Math.exp(-dt/t))
   const f=Math.max(0,x.force+x.slope*(x.a-x.initial))
   if(x.affected)force+=f
   for(const [j,r] of x.couplings)torque[j]+=f*r
  }
  for(let j=0;j<q.length;j++)delayed[j]=-(q[j]+.06*v[j])
  return {torque,force}
 }
}
