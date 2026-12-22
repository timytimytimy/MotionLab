// SI units. Grip anchors and proximal interphalangeal joints are separate measurements.
export const barSize = Object.freeze({length:2.2, collars:1.32, shaft:.029, sleeve:.05, rings:.81, plate:.45})

export function bodyDimensions(asset,rig,meta) {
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
  const {a,b}=rig.arms[0]
  return {height:hi-lo,outer:left-right,upper:a,lower:b,arm:a+b}
}
