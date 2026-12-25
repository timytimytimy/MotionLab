// The approved asset is already in head-joint coordinates (metres, Y up).
// Read its fixed, single-primitive GLB layout without a second scene loader.
import {BufferAttribute,BufferGeometry,DataTexture,DoubleSide,LinearFilter,
  LinearMipmapLinearFilter,MeshBasicMaterial,SRGBColorSpace} from 'three'
import {parseGLB} from '../human/skeleton.js'

export function readPortrait(buffer){
  const {gltf,offset}=parseGLB(buffer)
  const p=gltf.meshes[0].primitives[0]
  const mat=gltf.materials[p.material]
  const map=mat.pbrMetallicRoughness.baseColorTexture
  const image=gltf.images[gltf.textures[map.index].source]
  function view(index,Type){
    const b=gltf.bufferViews[index]
    if(b.byteStride)throw Error('Unexpected interleaved portrait data')
    return new Type(buffer,offset+(b.byteOffset??0),b.byteLength/Type.BYTES_PER_ELEMENT)
  }
  function attribute(index,size,Type=Float32Array){
    const a=gltf.accessors[index],data=view(a.bufferView,Type)
    if(a.byteOffset||a.count*size!==data.length||a.componentType!==(Type===Float32Array?5126:5123))
      throw Error('Unexpected portrait attribute')
    return new BufferAttribute(data,size)
  }
  const geometry=new BufferGeometry()
  geometry.setIndex(attribute(p.indices,1,Uint16Array))
  geometry.setAttribute('position',attribute(p.attributes.POSITION,3))
  geometry.setAttribute('normal',attribute(p.attributes.NORMAL,3))
  geometry.setAttribute('uv',attribute(p.attributes.TEXCOORD_0,2))
  return {geometry,jpeg:view(image.bufferView,Uint8Array)}
}

async function decodeJPEG(bytes){
  const url=URL.createObjectURL(new Blob([bytes],{type:'image/jpeg'}))
  try{
    const img=new Image()
    img.src=url
    await img.decode()
    const canvas=document.createElement('canvas')
    const w=canvas.width=img.naturalWidth,h=canvas.height=img.naturalHeight
    const ctx=canvas.getContext('2d')
    ctx.drawImage(img,0,0)
    return ctx.getImageData(0,0,w,h)
  }finally{URL.revokeObjectURL(url)}
}

export async function loadPortrait(source,decode=decodeJPEG){
  let buffer
  if(typeof source==='string'){
    const response=await fetch(source)
    if(!response.ok)throw Error('Portrait HTTP '+response.status)
    buffer=await response.arrayBuffer()
  }else buffer=source.buffer.slice(source.byteOffset,source.byteOffset+source.byteLength)
  const {geometry,jpeg}=readPortrait(buffer)
  const {data,width,height}=await decode(jpeg)
  if(!width||!height||width*height*4!==data.length)throw Error('Invalid portrait texture')
  return {geometry,pixels:new Uint8Array(data.buffer,data.byteOffset,data.byteLength),width,height}
}

// Share decoded pixels. Each stage owns its GPU resources and visibility state.
export function applyPortrait(head,{geometry,pixels,width,height}){
  const map=new DataTexture(pixels,width,height)
  map.colorSpace=SRGBColorSpace
  map.magFilter=LinearFilter
  map.minFilter=LinearMipmapLinearFilter
  map.generateMipmaps=true
  map.needsUpdate=true
  map.userData.canvasRGBA=true
  const material=new MeshBasicMaterial({map,side:DoubleSide,toneMapped:false})
  const previous=head.geometry,oldMaterial=head.material
  head.geometry=geometry.clone()
  head.material=material
  previous.dispose()
  oldMaterial.dispose()
}
