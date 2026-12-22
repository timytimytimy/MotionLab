// Rest-space coordinates in metres. These describe the visible direction of
// bundles for illustration, not measured fibre tracts or muscle activation.
export function fiberUV(name,x,y,z,cell) {
  x=Math.abs(x)
  let u=x+.36*z, v=y
  if (name.startsWith('pectoralis_major')) {
    const reach=.249-x+.24*(z-.14)
    const dy=y-(name.endsWith('clavicular')?1.21:name.endsWith('abdominal')?1.292:1.255)
    u=.184*Math.atan2(dy,reach)+.13*z
    v=Math.hypot(reach,dy)
  } else if (name.startsWith('deltoid')) {
    const reach=y-1.108
    const dx=(name.endsWith('lateral')?z-.074:x-.212+(z-.08)*.32)
    u=.184*Math.atan2(dx,reach)
    v=Math.hypot(dx,reach)
  } else if (name==='serratus_anterior') {
    v=z+.32*x
    u=y+.58*v-.6*(y-1.18)*v
  } else if (name==='rhomboids') {
    u=y+.97*x-.14*z; v=x-.54*y
  } else if(name==='trapezius_middle'){
    u=y-.10*x+.18*z;v=x
  } else if(name==='trapezius_upper'){
    u=.18*Math.atan2(y-1.318,.17-x)+.22*z;v=y-x
  } else if(name==='trapezius_lower'||name==='latissimus_dorsi'){
    const dx=.23-x,dy=(name==='trapezius_lower'?1.38:1.35)-y
    u=.205*Math.atan2(dy,dx)+.17*z;v=Math.hypot(dx,dy)
  } else if(/spinatus|teres_major|teres_minor|subscapularis|pectoralis_minor/.test(name)){
    u=y-.53*x+.17*z;v=x+.3*y
  } else if(/triceps|biceps_brachii|brachialis|coracobrachialis/.test(name)){
    u=x+.20*(y-1.05)+(name.startsWith('triceps')?-.58:.38)*z
  } else if(/carpi|digitorum|brachioradialis|palmaris|pollicis|pronator|supinator/.test(name)) {
    u=x+.21*(y-1)+.47*z
  } else if(name==='external_oblique'||name==='internal_oblique'){
    u=y+(name==='external_oblique'?-1:1)*(.63*x-.53*z)
    v=.72*y+.6*z
  } else if(/intercostal|transversus/.test(name)){
    u=y+.2*z;v=z-x
  } else if(/levator_scapulae|sternocleidomastoid/.test(name)) {
    u=x+.32*(y-1.31)+.17*z
  } else if(/rectus_femoris|vastus|femoris_long|tibialis|semitendinosus/.test(name)) {
    u=x+.09*y+.52*z
  }
  return [(u+.0017*Math.sin(27*v+cell)+.001*Math.sin(51*v+14*u))/.104+cell%7,v/.19]
}
const size=512
let cache
export function fiberSurface(){
  if(cache)return cache
  let seed=4211
  const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
  function noise(width,height){
    const grid=Float32Array.from({length:width*height},()=>rand()-.5)
    return (u,v)=>{
      const x=u*width,y=v*height
      const i=Math.floor(x),j=Math.floor(y)
      const a=(i&width-1),b=(i+1&width-1),p=(j&height-1)*width,q=(j+1&height-1)*width
      let f=x-i,g=y-j
      f=f*f*(3-2*f);g=g*g*(3-2*g)
      return (grid[p+a]*(1-f)+grid[p+b]*f)*(1-g)+(grid[q+a]*(1-f)+grid[q+b]*f)*g
    }
  }
  const bend=noise(8,4),coarse=noise(32,4),fine=noise(128,8),grain=noise(256,32),tone=noise(16,4)
  const data=new Float32Array(size*size),rgba=new Uint8Array(size*size*4)
  for(let j=0;j<size;j++)for(let i=0;i<size;i++){
    const v=j/size, u=i/size, x=u+.018*bend(u,v)+.0028*coarse(u,v)
    const band=coarse(x,v),line=fine(x,v)
    const phase=2*Math.PI*(15*x+.32*band+.32*tone(x,v))
    const groove=((1+Math.cos(phase))*.5)**5
    const glint=((1+Math.cos(phase+.98))*.5)**7
    const strands=Math.sin(2*Math.PI*(47*x+.52*band+.1*line))
    const l=.705+.35*band+.37*line+.17*grain(x,v)+.16*tone(x,v)+.094*strands-.245*groove+.135*glint+.04*(rand()-.5)
    const k=j*size+i
    data[k]=Math.min(1,Math.max(.16,l))
    rgba[4*k]=rgba[4*k+1]=rgba[4*k+2]=Math.round(255*data[k])
    rgba[4*k+3]=255
  }
  const levels=[data]
  for(let s=size;s>1;s/=2){
    const prev=levels[levels.length-1],next=new Float32Array(s*s/4)
    for(let y=0;y<s;y+=2)for(let x=0;x<s;x+=2){
      const k=y*s+x
      next[(y/2)*(s/2)+x/2]=(prev[k]+prev[k+1]+prev[k+s]+prev[k+s+1])*.25
    }
    levels.push(next)
  }
  return cache={size,levels,rgba}
}
