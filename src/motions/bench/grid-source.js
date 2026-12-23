// Offline: an object per grip/flare pair. Hosted: a hashed URL per pair.
// A pending request never owns a pose. On completion readers re-evaluate
// their current sliders, baseline and time, even while playback is paused.
export function gridSource(groups,load=async url=>{
  const response=await fetch(url)
  if(!response.ok)throw Error('HTTP '+response.status)
  return response.json()
}){
  const inflight=new Set(),listeners=new Set(),failed=new Set()
  const loaded=new Map()
  let revision=0
  for(const [pair,source] of Object.entries(groups))
    if(typeof source!=='string')loaded.set(pair,source)
  async function request(pair){
    inflight.add(pair)
    try{
      const data=await load(groups[pair])
      if(Object.keys(data).length!==27||Object.entries(data).some(
        ([key,value])=>!key.startsWith(pair+'_')||typeof value!=='string'||!value.length
      ))throw Error('张力数据不完整')
      loaded.set(pair,data)
    }catch{
      failed.add(pair)
    }finally{
      inflight.delete(pair)
      revision++
      for(const draw of listeners)draw()
    }
  }
  return {
    get revision(){return revision},
    subscribe(draw,signal){
      if(signal?.aborted)return
      listeners.add(draw)
      signal?.addEventListener('abort',()=>listeners.delete(draw),{once:true})
    },
    get(pair){return loaded.get(pair)},
    prepare(grips,flares){
      let pending=false
      for(const [grip] of grips)for(const [flare] of flares){
        const pair=grip+'_'+flare
        if(loaded.has(pair))continue
        if(failed.has(pair)||!Object.hasOwn(groups,pair))
          return {error:'张力数据加载失败，请刷新重试',failed:true}
        if(!inflight.has(pair))request(pair)
        pending=true
      }
      if(pending)return {error:'正在加载组合张力数据…',pending:true}
    }
  }
}
