// Palette from light salmon to saturated red. The fixed scale never
// renormalizes with time, pose selection, or constraint switches.
const stops=[[248,186,163],[243,134,106],[229,82,65],[204,38,48],[149,0,32]]
export function heatTint(ratio){
  const x=Math.min(1,Math.max(0,ratio))*4
  const i=Math.min(3,Math.floor(x))
  return stops[i].reduce((color,v,j)=>color*256+Math.round(v+(x-i)*(stops[i+1][j]-v)),0)
}
