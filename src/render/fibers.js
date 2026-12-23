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
    const lateral=name.endsWith('lateral')
    const dx=lateral?z-.074:x-.212+(z-.08)*(name.endsWith('posterior')?-.26:.32)
    u=.184*Math.atan2(dx,reach)
    v=Math.hypot(dx,reach)
    // Stagger the lines within the middle head while keeping a continuous UV field.
    if(lateral)u+=.004*Math.sin(158*dx)*Math.sin(36*(y-1.21))
  } else if (name==='rectus_abdominis'){
    // Shorter, very fine striations beneath the broad superficial sheath.
    u=2.6*x+.22*z; v=y*3.1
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
    const arm=x+.19*(y-1.05)-.216
    u=name.startsWith('triceps')
      ? (arm-.14*(z-.09))*(1+.48*Math.max(0,Math.min(1,(1.21-y)/.21)))
      : arm+.19*z
  } else if(/carpi|digitorum|brachioradialis|palmaris|pollicis|pronator|supinator/.test(name)) {
    u=name==='brachioradialis'||name.startsWith('extensor_carpi_radialis')
      ? z+.20*(y-1)-.19*x : x+.21*(y-1)+.21*z
  } else if(name==='external_oblique'||name==='internal_oblique'){
    u=y+(name==='external_oblique'?-1:1)*(.63*x-.53*z)
    v=.72*y+.6*z
  } else if(/intercostal|transversus/.test(name)){
    u=y+.2*z;v=z-x
  } else if(/levator_scapulae|sternocleidomastoid/.test(name)) {
    u=x+.32*(y-1.31)+.17*z
  } else if(/rectus_femoris|vastus|femoris_long|tibialis|semitendinosus/.test(name)) {
    u=x+.07*y+.17*z
  }
  return [(u+.0008*Math.sin(24*v+cell)+.00042*Math.sin(43*v+14*u))/.104+cell%7,v/.19]
}
const size=1024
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
  // Tileable fields in bind space. Short, bright silk filaments lie over
  // longer bundles. Colour, relief and roughness have different bandwidths.
  const drift=noise(8,4),bundle=noise(32,4),thread=noise(128,8)
  const silk=noise(256,16),pores=noise(512,64),pigment=noise(16,4)
  const data=new Float32Array(size*size),rgba=new Uint8Array(size*size*4)
  const relief=new Uint8Array(rgba.length)
  const byte=v=>Math.round(255*Math.max(0,Math.min(1,v)))
  for(let j=0;j<size;j++)for(let i=0;i<size;i++){
    const v=j/size,u=i/size,x=u+.013*drift(u,v)+.002*bundle(u,v)
    const band=bundle(x,v),line=thread(x,v),fine=silk(x,v),grain=pores(x,v)
    const gleam=Math.max(0,line+.6*fine+.15*band)**2
    const l=.726+.17*band+.14*line+.09*fine+.06*grain+.10*pigment(x,v)+.46*gleam
    const k=j*size+i
    data[k]=Math.min(1,l)
    rgba[4*k]=rgba[4*k+1]=rgba[4*k+2]=byte(data[k])
    rgba[4*k+3]=255
    relief[4*k]=byte(.5+.32*band+.36*line+.14*fine+.05*grain)
    relief[4*k+1]=byte(.83-.31*gleam-.12*band)
    relief[4*k+3]=255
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
  return cache={size,levels,rgba,relief}
}
