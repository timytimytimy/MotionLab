// Each mounted view owns its renderer and GPU resources, including shared maps.
export function observeStage(canvas,resize,scene,renderer){
  const observer=new ResizeObserver(resize)
  observer.observe(canvas)
  let closed=false
  return ()=>{
    if(closed)return
    closed=true
    observer.disconnect()
    const resources=new Set()
    scene.traverse(node=>{
      if(node.geometry)resources.add(node.geometry)
      if(node.skeleton)resources.add(node.skeleton)
      for(const mat of [node.material].flat()){
        if(!mat)continue
        for(const prop of Object.values(mat))if(prop?.isTexture)resources.add(prop)
        resources.add(mat)
      }
    })
    for(const obj of resources)obj.dispose?.()
    scene.clear()
    renderer.dispose?.()
    renderer.forceContextLoss?.()
  }
}
