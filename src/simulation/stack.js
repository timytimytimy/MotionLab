import grid from './stack-grid.json' with {type:'json'}
import {pressureTarget,cavity} from './spine.js'

// Absolute link offsets from the hip-to-rack frame. Reproject interpolated
// angles onto both endpoint constraints using the local position Jacobian.
export function stackAngles(links,amount){
 const k=Math.max(0,Math.min(grid.length-1,5+amount*10)),i=Math.min(grid.length-2,Math.floor(k))
 const q=grid[i].map((x,j)=>x+(grid[i+1][j]-x)*(k-i))
 for(let it=0;it<4;it++){
  let dy=0,dz=0,a=0,b=0,d=0
  const J=links.map(([y,z],j)=>{
   const c=Math.cos(q[j]),s=Math.sin(q[j]),u=y*c-z*s,v=y*s+z*c
   dy+=u-y;dz+=v-z;a+=v*v;b-=u*v;d+=u*u
   return [-v,u]
  })
  if(Math.hypot(dy,dz)<1e-11)return q
  const det=a*d-b*b
  if(!(det>1e-12))break
  J.forEach(([u,v],j)=>{q[j]-=(u*(d*dy-b*dz)+v*(a*dz-b*dy))/det})
 }
 throw RangeError('脊柱端点不可达')
}

export function chamberState(result,options){
 const gas=result?.link?.air??result?.pull?.air??(options.coupling?cavity(options.coupling):pressureTarget(options.pressure??12))
 const drives=gas.active.map((x,i)=>x/[4800,710,635][i])
 // Reference-to-brace shortening for display plus the solver's incremental
 // compliance. Do not feed the display stroke back into the pressure solve.
 const travel=drives.map((u,i)=>u*[.012,.024,.008][i]+gas.displacement[i])
 return {pressure:gas.pressure,drives,travel,forces:gas.active}
}
