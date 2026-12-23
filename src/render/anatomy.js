import {createTendonLinks} from './tendon-links.js'
import { buildTendonMask } from './tendons.js'
import {fiberUV, fiberSurface} from './fibers.js'
import { canvasRenderer } from './canvas.js'
import * as T from 'three'
import meta from '../../assets/human-muscle-rig.json' with { type: 'json' }
const color = (x) => new T.Color(x)
function applyFibers(geo, material, cells) {
  const {position,palette}=geo.attributes
  const coords=new Float32Array(2*position.count)
  for(let i=0;i<position.count;i++){
    const cell=Math.floor(palette.getX(i)*512)
    coords.set(fiberUV(cells[cell],position.getX(i),position.getY(i),position.getZ(i),cell),i*2)
  }
  geo.setAttribute('uv',new T.BufferAttribute(coords,2))
  const {size,rgba}=fiberSurface()
  const map=new T.DataTexture(rgba,size,size,T.RGBAFormat)
  map.wrapS=map.wrapT=T.RepeatWrapping
  map.generateMipmaps=true
  map.minFilter=T.LinearMipmapLinearFilter
  map.magFilter=T.LinearFilter
  map.anisotropy=4
  map.needsUpdate=true
  material.map=map
  material.bumpMap=map
  material.bumpScale=.00056
  material.roughness=.5
}
export function anatomy(scene, asset, rig, {
  groupFor=()=>-1, categories=[], studyColor=()=>null,
  boneTint=()=>null
}={}) {
  const { gltf, buffer, offset } = asset
  const cells = Object.fromEntries(meta.structures.map((a) => [a.cell, a.base]))
  for (const p of meta.patches) cells[p.cell] = p.covering.replace(/_[lr]$/, '')
  const read = (i) => {
    const a = gltf.accessors[i],
      b = gltf.bufferViews[a.bufferView],
      size = { VEC3: 3, VEC4: 4, VEC2: 2, SCALAR: 1 }[a.type]
    const type = {
      5126: Float32Array,
      5123: Uint16Array,
      5121: Uint8Array,
      5125: Uint32Array,
    }[a.componentType]
    return new T.BufferAttribute(
      new type(
        buffer,
        offset + (a.byteOffset || 0) + (b.byteOffset || 0),
        a.count * size,
      ),
      size,
    )
  }
  const meshes = {}
  for (const p of gltf.meshes[0].primitives) {
    const g = new T.BufferGeometry(),
      name = p.extras.layer
    for (const [key, attr] of Object.entries({
      position: 'POSITION',
      normal: 'NORMAL',
      skinIndex: 'JOINTS_0',
      skinWeight: 'WEIGHTS_0',
      palette: 'TEXCOORD_0',
    }))
      g.setAttribute(key, read(p.attributes[attr]))
    g.setIndex(read(p.indices))
    g.setAttribute(
      'color',
      new T.BufferAttribute(
        new Float32Array(g.attributes.position.count * 3),
        3,
      ),
    )
    const m = new T.SkinnedMesh(
      g,
      new T.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.61,
        side: T.DoubleSide,
      }),
    )
    if(name==='muscles')applyFibers(g,m.material,cells)
    m.frustumCulled = false
    m.bind(rig.skeleton, new T.Matrix4())
    scene.add(m)
    meshes[name] = m
  }
  scene.add(rig.root)
  // This asset groups the larynx with the connective tissues. Keep the
  // original index for the unfiltered anatomy view. Never edit the GLB.
  const tissue = meshes.connective?.geometry
  const originalTissue = tissue?.index
  let connectiveIndex
  if (tissue) {
    const indices = []
    const { palette } = tissue.attributes
    for (let i = 0; i < originalTissue.count; i += 3) {
      const cell = Math.floor(palette.getX(originalTissue.getX(i)) * 512)
      if (cells[cell] === 'larynx') continue
      for (let j = 0; j < 3; j++) indices.push(originalTissue.getX(i+j))
    }
    connectiveIndex = new T.BufferAttribute(new originalTissue.array.constructor(indices), 1)
  }
  // A separate index buffer lets the two layers share skinning, colours and fibres.
  // Resolve the nearest surface before blending, so overlapping faces and the
  // back of a muscle never multiply its opacity.
  const body=meshes.muscles
  const whole=body.geometry.index
  const veil=new T.BufferGeometry()
  for(const [key,attr] of Object.entries(body.geometry.attributes))veil.setAttribute(key,attr)
  function pass(material,order){
    const m=new T.SkinnedMesh(veil,material)
    material.forceSinglePass=true
    material.transparent=true
    m.frustumCulled=false
    m.renderOrder=order
    m.bind(rig.skeleton,new T.Matrix4())
    m.visible=false
    scene.add(m)
    return m
  }
  const mask=pass(new T.MeshBasicMaterial({side:T.DoubleSide,colorWrite:false,depthWrite:true}),1)
  mask.material.userData.skipCanvas=true
  const overlay=pass(body.material.clone(),2)
  overlay.material.depthWrite=false
  overlay.material.depthFunc=T.EqualDepth
  overlay.material.userData.surface=true
  const subset=()=>new T.BufferAttribute(new whole.array.constructor(whole.count),1)
  const deepIndex=subset(),surfaceIndex=subset()
  veil.setIndex(surfaceIndex)
  let batches = []
  let heat=false
  const tendonMask=buildTendonMask(body.geometry,meta)
  const links=createTendonLinks(scene,meshes,meta)
  let showTendons=true
  // Compose after heat/focus. Only the muscle belly follows the active colour scale.
  function shade(c,i,ao,r,g,b) {
    const w=showTendons ? tendonMask[i]/255 : 0
    const ivory=w*(.72+.28*ao), belly=ao*(1-w)
    c.setXYZ(i,r*belly+1.15*ivory,g*belly+1.03*ivory,b*belly+.84*ivory)
  }
  function layers(mode, groups, study, surface, visible=null, {connective=true,tendons=true,bridges=true}={}) {
    showTendons=tendons
    const fade=mode==='tension' && !study && surface?.opacity<1 && surface.bases.size
    mask.visible=overlay.visible=!!fade && surface.opacity>0
    if(fade)overlay.material.opacity=surface.opacity
    heat=mode==='tension'
    batches = []
    const byCell = {}
    const targeted = mode === 'study' || (heat && !!study)
    const showConnective = heat && connective && !targeted && !visible
    if (tissue) tissue.setIndex(heat ? connectiveIndex : originalTissue)

    for (const [name, m] of Object.entries(meshes)) {
      const muscle = name === 'muscles',
        bone = name === 'bones',
        shell = name === 'shell'
      m.visible =
        bone || mode === 'muscles' || (name === 'connective' && showConnective) ||
        ((mode === 'focus' || targeted || heat) && muscle)
      if (!m.visible) continue
      const g = m.geometry,
        { palette:uv, color: c } = g.attributes,
        table = {}
      for (const [i, base] of Object.entries(cells)) {
        const group = groupFor(base),
          active = group >= 0 && groups.includes(group)
        const tint = bone
          ? heat && targeted ? '#808894' : (boneTint(base,mode) ?? '#efe7d9')
          : active
            ? categories[group].color
            : shell
              ? '#b8bbc1'
              : muscle
                ? '#b8b7b8'
                : '#e3d8cc'
        // Fixed ivory, independent of active tension and comparison colours.
        const selected = name === 'connective' && heat ? '#f2e3c6' : muscle && heat
          ? ((targeted ? study.includes(base) : !visible || visible.has(base)) ? '#a4a7af' : null)
          : muscle && targeted ? studyColor(study, base) : tint
        table[i] = selected ? color(selected) : null
        if (muscle && selected && (heat || targeted || active)) {
          const side = meta.structures.find((q) => q.cell === Number(i))?.side
          const patch = meta.patches.find((q) => q.cell === Number(i))
          const batch = {
            base,
            side: side === 'left' || patch?.covering.endsWith('_l') ? 'l' : 'r',
            tint: table[i],
            indices: [],
            ao: [],
          }
          batches.push(batch)
          byCell[i] = batch
        }
        if (muscle && mode === 'focus' && !active) table[i] = null
      }
      const deepFocus=fade ? surface.selected : null
      for (let i = 0; i < uv.count; i++) {
        const col = table[Math.floor(uv.getX(i) * 512)]
        if (!col) continue
        const ao = 0.20 + 0.80 * Math.max(0, (uv.getY(i) * 8 - 0.5) / 7) ** 1.27
        if(muscle)shade(c,i,ao,col.r,col.g,col.b)
        else c.setXYZ(i, col.r * ao, col.g * ao, col.b * ao)
        const batch = muscle && byCell[Math.floor(uv.getX(i) * 512)]
        if (batch) {
          batch.indices.push(i)
          // Deep muscles retain occlusion baked under their covering tissue.
          batch.ao.push(heat && (targeted || deepFocus?.has(batch.base)) ? .72+.28*ao : ao)
        }
      }
      if (muscle) {
        if (mode === 'focus' || targeted || fade || visible) {
          let kept=0,front=0
          for(let i=0;i<whole.count;i+=3){
            const cell=Math.floor(uv.getX(whole.array[i])*512)
            if(!table[cell])continue
            const outer=fade && surface.bases.has(cells[cell])
            const dest=outer?surfaceIndex.array:deepIndex.array
            const start=outer?front:kept
            for(let j=0;j<3;j++)dest[start+j]=whole.array[i+j]
            if(outer)front+=3
            else kept+=3
          }
          g.setIndex(deepIndex)
          g.setDrawRange(0,kept)
          veil.setDrawRange(0,front)
          deepIndex.needsUpdate=true
          if(front)surfaceIndex.needsUpdate=true
        } else {
          g.setIndex(whole)
          g.setDrawRange(0,whole.count)
        }
      }
      c.needsUpdate = true
    }
    const activeBases=new Set(batches.map(b=>b.base))
    const allowed=base=>body.visible && tendons && (mode==='muscles'||activeBases.has(base))
      && !(fade&&surface.bases.has(base))
    const available=links.show(allowed,bridges!==false&&bridges!=='off')
    const only=available && bridges==='only'
    if(only){
      body.visible=overlay.visible=mask.visible=false
      if(meshes.connective)meshes.connective.visible=false
    }
    return {available,only}
  }
  // Follow the visible skinned mesh even when moving the camera while paused.
  layers.anchor = (base,side) => {
    const batch=batches.find(b=>b.base===base&&b.side===side&&b.indices.length)
    if(!batch||!body.visible)return null
    const sum=new T.Vector3(), point=new T.Vector3()
    const count=Math.min(batch.indices.length,40)
    for(let i=0;i<count;i++){
      const index=batch.indices[Math.floor(i*batch.indices.length/count)]
      sum.add(body.getVertexPosition(index,point))
    }
    return sum.divideScalar(count).applyMatrix4(body.matrixWorld)
  }
  layers.animate = (frame) => {
    links.update()
    if (!meshes.muscles.visible) return
    const c = meshes.muscles.geometry.attributes.color
    for (const b of batches) {
      const values = frame.highlights[b.side]
      const strength = values?.[b.base] ?? values?.default ?? 0
      if(heat)b.tint.setHex(frame.tensionColors?.[b.base] ?? 0xa4a7af)
      if(heat&&frame.focusMuscles?.includes(b.base))b.tint.multiplyScalar(1.32)
      const { r, g, b: blue } = b.tint
      const red = heat ? r : r * (.92 + .34 * strength),
        green = heat ? g : g*1.14 + 0.105 * (1 - strength),
        sky = heat ? blue : blue*1.11 + 0.087 * (1 - strength)
      for (let n = 0; n < b.indices.length; n++) {
        const a = b.ao[n]
        shade(c,b.indices[n],a,red,green,sky)
      }
    }
    if (batches.length) c.needsUpdate = true
  }
  return layers
}

export function createStage(canvas) {
  const context = canvas.getContext('webgl2', { alpha: true, antialias: true })
  const renderer = context
    ? new T.WebGLRenderer({ canvas, context, alpha: true, antialias: true })
    : canvasRenderer(canvas)
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
  const scene = new T.Scene(),
    cam = new T.OrthographicCamera(-1, 1, 1, -1, 0.01, 20)
  scene.add(new T.HemisphereLight(0xf9f6f7, 0xadb5c7, 1.08))
  for (const [x, y, z, intensity, tint] of [
    [-2, 4, 2, 2.38, 0xfff2e7],
    [2, 2, -3, 2.45, 0xc8dcff],
    [-1, -3, -1, 1.84, 0xffefe9],
  ]) {
    const light = new T.DirectionalLight(tint, intensity)
    light.position.set(x, y, z)
    scene.add(light)
  }
  return {scene,cam,renderer}
}
