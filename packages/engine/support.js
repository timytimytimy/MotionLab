// Map contact patches to nonnegative friction-pyramid edge weights.
// The optimizer is injected. A failed equilibrium is never relaxed here.
const sum=(a,b,k=1)=>a.map((v,i)=>v+k*b[i])
const zero=[0,0,0]
const flat=r=>[...r.forceN,...r.momentNm]
const cross=(a,b)=>a.map((_,i)=>a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3])

export function solveSupport(sites,target,recruit){
 if(!sites.length)return {error:'缺少接触点'}
 const E=Array.from({length:6},()=>[]),gradient=[],directions=[]
 for(const {point,forceN:[fx,fy,fz]} of sites){
  const mu=.5
  for(const [x,z] of [[1,0],[-1,0],[0,1],[0,-1]]){
   const dir=[x*mu,1,z*mu]
   directions.push(dir)
   const col=dir.concat(cross(point,dir))
   E.forEach((r,i)=>r.push(col[i]))
   gradient.push(-2*(fy/4+(x*fx+z*fz)/(2*mu))/5000)
  }
 }
 const r=recruit({E,b:flat(target).map(x=>x/5000),gradient,capacity:gradient.map(()=>5000),R:[],bias:[]})
 if(!r.y)return {error:'接触约束无解，请检查轨迹与支撑范围'}
 const contacts=sites.map(({point,id},i)=>({point,id,forceN:r.y.slice(i*4,i*4+4).reduce((s,v,j)=>sum(s,directions[i*4+j],v),zero)}))
 return {contacts}
}
