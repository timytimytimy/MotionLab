// Németh et al. 1983, Table II, pooled net isometric moment (N m).
// This is an external comparator only. Never assign it to an individual.
const cohort=[[0,136],[30,184],[60,209],[90,245]]
function interpolate(rows,x){
 for(const [i,[b,y]] of rows.entries()){
  if(Math.abs(x-b)<1e-8)return y
  if(x<b){
   if(!i)return null
   const [a,v]=rows[i-1]
   return v+(x-a)*(y-v)/(b-a)
  }
 }
 return null
}
export const hipReference=x=>interpolate(cohort,x)
// Interpolate across hip angle, then across bracketed knee angles.
// No nearest-neighbour extrapolation from sparse tests.
export function voluntaryHip(tests,hip,knee){
 const groups=new Map()
 for(const [x,y,t] of tests){
  if(!groups.has(y))groups.set(y,[])
  groups.get(y).push([x,t])
 }
 const sort=(a,b)=>a[0]-b[0]
 const curves=[...groups].sort(sort).map(([y,rows])=>[y,interpolate(rows.sort(sort),hip)])
 return interpolate(curves.filter(([,v])=>v!==null),knee)
}

// Invert the isometric activation-force curve, holding structural strength
// and slack length fixed. The resulting drive ceiling is an assumption of
// common voluntary drive, not a rescaling of the measured joint demand.
export function hipDrive(block,indices,measured){
 const family=indices.filter(i=>block.arms[i][0]<0)
 const torque=a=>family.reduce((v,i)=>{
  const u=block.tissues[i]
  return v-block.arms[i][0]*(u.force(a)-u.idle)
 },0)
 const ceiling=torque(1)
 if(measured===null||measured>=ceiling)return {measured,ceiling,drive:1}
 let lo=0,hi=1
 for(let n=0;n<32;n++){
  const mid=(lo+hi)/2
  if(torque(mid)<measured)lo=mid
  else hi=mid
 }
 block.maxDrive=block.caps.map(()=>1)
 for(const i of family)block.maxDrive[i]=hi
 return {measured,ceiling,drive:hi}
}
