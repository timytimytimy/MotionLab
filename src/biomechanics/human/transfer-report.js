import {gravity} from './mass.js'

// Positive external flexion. Use the same physical origin and axis for
// the weight, inertial load, plate reaction and transported section load.
export function transferReport(inverse,kg,centres,discs){
 const origin=centres[0],bar=inverse.needs.find(x=>x.id==='bar')
 const about=({point:p,forceN:f,coupleNm:c})=>
  (p[2]-origin[2])*f[1]-(p[1]-origin[1])*f[2]-(c?.[0]??0)
 const arm=bar.point[2]-origin[2],weight=arm*kg*gravity
 const inertia=about(bar)-weight,support=-about(inverse.plate)
 const trunk=discs[0].moment-about(bar)-support
 const changes=discs.slice(1).map((upper,i)=>{
  const a=centres[i],b=centres[i+1]
  const transport=(b[2]-a[2])*upper.fy-(b[1]-a[1])*upper.fz
  const difference=discs[i].moment-upper.moment
  return {transport,local:difference-transport,difference}
 })
 return {arm,weight,inertia,support,trunk,changes}
}
