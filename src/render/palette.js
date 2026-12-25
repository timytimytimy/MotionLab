// Palette from light salmon to saturated red. The fixed scale never
// renormalizes with time, pose selection, or constraint switches.
const stops=[[248,186,163],[243,134,106],[229,82,65],[204,38,48],[149,0,32]]
export function heatTint(ratio){
  const x=Math.min(1,Math.max(0,ratio))*(stops.length-1)
  const i=Math.min(stops.length-2,Math.floor(x))
  return stops[i].reduce((color,v,j)=>color*256+Math.round(v+(x-i)*(stops[i+1][j]-v)),0)
}

// Inputs to the renderer are normalized by the model's fixed reference,
// never by the maximum of the currently displayed muscles.
export const muscleBase=0xd47b65, neutral=0xa4a7af
export const roles=Object.freeze({
  flexor:'#f37654',extensor:'#76bded',
  primary:'#ee3035',assist:'#ff795b',stabilizer:'#ff9b95',antagonist:'#8ba8ff',rotator:'#e9888c'
})
export const studyTints=['#fd3139','#ff7565',roles.stabilizer]
export const jointTints=['#ff894e','#57d4c5','#9caaff']
export const jointColor=(joints,key)=>jointTints[joints.indexOf(key)%jointTints.length]
export const boneTints={scapula:'#ff762d',clavicle:'#29cec1'}
export const forceLevel=ratio=>Math.sqrt(Math.max(0,Math.min(1,ratio)))
export const forceTint=ratio=>Number.isFinite(ratio)?heatTint(forceLevel(ratio)):neutral
const rise=[255,49,63],fall=[39,141,255]
// Display only. The table still reports the signed difference to 0.1 N.
// Use symmetric scales so swapping A and B changes only the hue.
export function relativeTint(a,b){
 if(!Number.isFinite(a)||!Number.isFinite(b))return neutral
 const delta=b-a,scale=Math.max(a,b,500)
 const u=Math.min(1,Math.max(0,(Math.abs(delta)/scale-.02)/.10))
 const mix=u*u*(3-2*u)
 const rgb=delta>0?rise:fall
 return rgb.reduce((hex,x,i)=>{
  const base=(neutral>>(16-8*i))&255
  return hex*256+Math.round(base+(x-base)*mix)
 },0)
}
export function deltaTint(r){
  if(!Number.isFinite(r)||r===0)return neutral
  const dest=r>0?rise:fall
  const mix=Math.min(1,Math.sqrt(Math.abs(r)/.12))
  return [179,182,189].reduce((c,x,i)=>256*c+Math.round(x+(dest[i]-x)*mix),0)
}
export function muscleView({atlas=false,diff=false,missing=false}={}){
  return atlas?'atlas':diff?'difference':missing?'missing':'heat'
}
// CSS legends are generated at build time from the same transfer functions.
export function paletteCSS(){
  const hex=n=>'#'+n.toString(16).padStart(6,'0')
  const heat=stops.map((_,i)=>{
    const x=i/(stops.length-1)
    return hex(heatTint(x))+' '+(x*x*100)+'%'
  })
  return ':root{--heat-scale:linear-gradient(90deg,'+heat.join(',')+');'+
    '--delta-scale:linear-gradient(90deg,'+[-1,0,1].map(x=>hex(deltaTint(x))).join(',')+');'+
    '--muscle-base:'+hex(muscleBase)+';--neutral:'+hex(neutral)+';'+
    jointTints.map((c,i)=>'--joint-'+i+':'+c+';').join('')+'}'
}

export const floorTint='#e3aaee'
