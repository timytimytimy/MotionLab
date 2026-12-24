import bytes from './inverse-bytes.js'
let engine
export function inertialLoads(prev,now,next,dt){
 if(!(dt>0&&Number.isFinite(dt))||now.length>64||prev.length!==now.length||next.length!==now.length)
  throw RangeError('无效三维采样')
 if(!engine){
  const module=new WebAssembly.Module(Uint8Array.from(atob(bytes),c=>c.charCodeAt(0)))
  engine=new WebAssembly.Instance(module,{env:{atan2:Math.atan2}}).exports
 }
 const data=new Float64Array(engine.memory.buffer,engine.buffer(),32*now.length)
 now.forEach(({name,m,I},i)=>{
  const k=i*32
  data[k]=m
  data.set(I,k+1)
  for(const [t,row] of [prev[i],now[i],next[i]].entries()){
   if(row.name!==name||!Number.isFinite(row.m)||row.m!==m||m<0||row.pos.length!==3||
    row.q.length!==4||Math.abs(Math.hypot(...row.q)-1)>1e-5||I.length!==3||I.some(x=>x<0))throw RangeError('刚体参数不一致')
   data.set(row.pos,k+4+7*t)
   data.set(row.q,k+7+7*t)
  }
 })
 engine.solve(now.length,dt)
 if(!data.every(Number.isFinite))throw Error('刚体逆动力学出现非有限值')
 return now.map(({name,pos},i)=>({id:name,point:pos,forceN:Array.from(data.slice(32*i+28,32*i+31)),
  coupleNm:Array.from(data.slice(32*i+25,32*i+28))}))
}
