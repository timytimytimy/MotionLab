export function measureSurface(asset,meta) {
  const {gltf,offset,buffer}=asset
  const cells=new Set(meta.structures.filter(a=>a.base==='deltoid_lateral').map(a=>a.cell))
  const read=i=>new Float32Array(buffer,offset+gltf.bufferViews[gltf.accessors[i].bufferView].byteOffset)
  let hi=-Infinity,lo=Infinity,left=-Infinity,right=Infinity
  for (const {attributes} of gltf.meshes[0].primitives){
    const xyz=read(attributes.POSITION),uv=read(attributes.TEXCOORD_0)
    for(let i=0;i<gltf.accessors[attributes.POSITION].count;i++){
      const y=xyz[3*i+1]
      lo=Math.min(lo,y);hi=Math.max(hi,y)
      if(cells.has(Math.floor(512*uv[2*i]))){
        left=Math.max(left,xyz[3*i]);right=Math.min(right,xyz[3*i])
      }
    }
  }
  return {height:hi-lo,outer:left-right}
}
