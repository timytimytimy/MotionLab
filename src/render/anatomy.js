import {coreLayer} from './core.js'
import {surfaceLayer} from './surface.js'
import {headLayer} from './head.js'
import {fitForearms} from './forearm.js'
import {createTendonLinks} from './tendon-links.js'
import { buildTendonMask } from './tendons.js'
import {fiberUV, fiberSurface} from './fibers.js'
import { canvasRenderer } from './canvas.js'
import * as T from 'three'
import meta from '../../assets/human-muscle-rig.json' with { type: 'json' }
import {muscleBase,neutral,roles} from './palette.js'
const color = (x) => new T.Color(x)
function applyFibers(geo, material, cells) {
  const {position,palette}=geo.attributes
  const coords=new Float32Array(2*position.count)
  for(let i=0;i<position.count;i++){
    const cell=Math.floor(palette.getX(i)*512)
    coords.set(fiberUV(cells[cell],position.getX(i),position.getY(i),position.getZ(i),cell),i*2)
  }
  geo.setAttribute('uv',new T.BufferAttribute(coords,2))
  const {size,rgba,relief}=fiberSurface()
  material.map=tile(rgba,size)
  material.bumpMap=material.roughnessMap=tile(relief,size)
  material.bumpScale=.00021
  material.roughness=.76
}
function tile(rgba,size){
  const map=new T.DataTexture(rgba,size,size,T.RGBAFormat)
  map.wrapS=map.wrapT=T.RepeatWrapping
  map.generateMipmaps=true
  map.minFilter=T.LinearMipmapLinearFilter
  map.magFilter=T.LinearFilter
  map.anisotropy=4
  map.needsUpdate=true
  return map
}

// Only enrich the transition where the white attachment and muscle meet.
// Reuse the filtered map sample, so glints disappear smoothly at a distance.
function silk(shader){
  shader.vertexShader='attribute float attachment; varying float vAttachment;\n'+
    shader.vertexShader.replace('#include <begin_vertex>',`#include <begin_vertex>
      vAttachment=attachment;`)
  shader.fragmentShader='varying float vAttachment;\n'+
    shader.fragmentShader.replace('#include <map_fragment>',`#include <map_fragment>
      float feather=4.0*vAttachment*(1.0-vAttachment);
      float shine=max(0.0,sampledDiffuseColor.r-0.76);
      diffuseColor.rgb=mix(diffuseColor.rgb,vec3(0.94,0.89,0.82),2.2*shine*feather);`)
}

// Artistic wash over the anterior abdominal wall, never a new anatomical
// surface. Confine it to the unfiltered view and keep local dissection clear.
function sheathMask({position,palette},cells){
  const mask=new Uint8Array(position.count)
  const ramp=T.MathUtils.smoothstep
  for(let i=0;i<mask.length;i++){
    const base=cells[Math.floor(palette.getX(i)*512)]
    if(base!=='rectus_abdominis'&&base!=='external_oblique')continue
    const x=Math.abs(position.getX(i)),y=position.getY(i),z=position.getZ(i)
    const edge=x+.004*Math.sin(y*152+z*36)+.015*Math.sin((y-1)*10)
    const front=base==='rectus_abdominis'?1:ramp(z,.105,.16)
    mask[i]=Math.round(230*front*(1-ramp(edge,.053,.132))*ramp(y,.77,.86)*(1-ramp(y,1.105,1.20)))
  }
  return mask
}
export function anatomy(scene, asset, rig, {
  groupFor=()=>-1, categories=[], studyColor=()=>null,
  boneTint=()=>null, forearmFit=fitForearms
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
  let updateElbows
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
    if(name==='muscles')updateElbows=forearmFit(g,meta,rig)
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
  const tendonMask=buildTendonMask(body.geometry,meta)
  const sheath=sheathMask(body.geometry.attributes,cells)
  const edge=new T.BufferAttribute(new Uint8Array(tendonMask.length),1,true)
  body.geometry.setAttribute('attachment',edge)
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
  body.material.onBeforeCompile=overlay.material.onBeforeCompile=silk
  const links=createTendonLinks(scene,meshes,meta)
  const showHead=headLayer(meshes,rig,cells)
  // Compose after heat/focus. Only the muscle belly follows the active colour scale.
  function shade(c,i,ao,r,g,b) {
    const w=edge.array[i]/255
    const ivory=w*(.72+.28*ao), belly=ao*(1-w)
    c.setXYZ(i,r*belly+1.18*ivory,g*belly+1.10*ivory,b*belly+1.02*ivory)
  }
  function layers(mode, groups, study, surface=surfaceLayer(), visible=null, {connective=true,tendons=true,bridges=true,head=true}={}) {
    if(!tendons)edge.array.fill(0)
    else if(study || visible || mode!=='tension')edge.array.set(tendonMask)
    else for(let i=0;i<edge.count;i++)edge.array[i]=Math.max(tendonMask[i],sheath[i])
    edge.needsUpdate=true
    const fade=(mode==='tension'||mode==='focus') && !study && surface?.opacity<1 && surface.bases.size
    mask.visible=overlay.visible=!!fade && surface.opacity>0
    if(fade)overlay.material.opacity=surface.opacity
    heat=mode==='tension'
    batches = []
    const byCell = {}
    const targeted = mode === 'study' || (heat && !!study)
    const showConnective = heat && connective && !targeted && !visible
    if (tissue) tissue.setIndex(heat ? connectiveIndex : originalTissue)

    const covered=showHead(head && mode!=='bones')
    for (const [name, m] of Object.entries(meshes)) {
      const muscle = name === 'muscles',
        bone = name === 'bones',
        shell = name === 'shell'
      m.visible =
        bone || (mode === 'muscles' && !(shell && covered)) || (name === 'connective' && showConnective) ||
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
            ? roles[categories[group].role]??categories[group].color
            : shell
              ? '#b8bbc1'
              : muscle
                ? '#b8b7b8'
                : '#e3d8cc'
        // Fixed ivory, independent of active tension and comparison colours.
        const selected = name === 'connective' && heat ? '#f4eee6' : muscle && heat
          ? ((targeted ? study.includes(base) : !visible || visible.has(base)) ? neutral : null)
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
        const ao = 0.29 + 0.71 * Math.max(0, (uv.getY(i) * 8 - 0.5) / 7) ** 1.16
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
  let core
  layers.animate = (frame) => {
    if(frame.core?.show&&!core)core=coreLayer(scene,rig,body.geometry,cells,whole)
    core?.(frame)
    updateElbows?.()
    links.update()
    if (!meshes.muscles.visible) return
    const c = meshes.muscles.geometry.attributes.color
    for (const b of batches) {
      const values = frame.highlights[b.side]
      const strength = values?.[b.base] ?? values?.default ?? 0
      if(heat){
        const atlas=frame.muscleView==='atlas'
        // Keep unmeasured tissue in anatomical colour. Grey still means
        // missing or unchanged in comparison and unavailable frames.
        const fallback=frame.muscleView==='difference'||frame.muscleView==='missing'?neutral:muscleBase
        b.tint.setHex(atlas?muscleBase:((frame.tensionColorsBySide?.[b.side]??frame.tensionColors)?.[b.base]??fallback))
        if(!atlas&&frame.focusMuscles?.includes(b.base))b.tint.multiplyScalar(1.13)
      }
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
  scene.add(new T.HemisphereLight(0xfffaf7, 0xcfd8e4, 1.46))
  for (const [x, y, z, intensity, tint] of [
    [-2, 4, 3, 2.28, 0xfff6ec],
    [2, 2, -3, 2.10, 0xe0ebff],
    [-1, -3, -1, 1.62, 0xffefe9],
  ]) {
    const light = new T.DirectionalLight(tint, intensity)
    light.position.set(x, y, z)
    scene.add(light)
  }
  return {scene,cam,renderer}
}
