// Palette from light apricot to saturated red. The fixed scale never
// renormalizes with time, pose selection, or constraint switches.
const stops=[[246,222,186],[255,157,76],[251,70,45],[218,21,49],[149,0,32]]
export function heatTint(ratio){
  const x=Math.min(1,Math.max(0,ratio))*4
  const i=Math.min(3,Math.floor(x))
  return stops[i].reduce((color,v,j)=>color*256+Math.round(v+(x-i)*(stops[i+1][j]-v)),0)
}
