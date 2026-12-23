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
  let batches = []
  let heat=false
  function layers(mode, groups, study) {
    heat=mode==='tension'
    batches = []
    const byCell = {}
    const targeted = mode === 'study' || (heat && !!study)

    for (const [name, m] of Object.entries(meshes)) {
      const muscle = name === 'muscles',
        bone = name === 'bones',
        shell = name === 'shell'
      m.visible =
        bone || mode === 'muscles' || ((mode === 'focus' || targeted || heat) && muscle)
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
        const selected = muscle && heat
          ? (!targeted || study.includes(base) ? '#a4a7af' : null)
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
      const keep = []
      for (let i = 0; i < uv.count; i++) {
        const col = table[Math.floor(uv.getX(i) * 512)]
        if (!col) continue
        const ao = 0.20 + 0.80 * Math.max(0, (uv.getY(i) * 8 - 0.5) / 7) ** 1.27
        c.setXYZ(i, col.r * ao, col.g * ao, col.b * ao)
        const batch = muscle && byCell[Math.floor(uv.getX(i) * 512)]
        if (batch) {
          batch.indices.push(i)
          batch.ao.push(ao)
        }
      }
      if (muscle) {
        const idx = read(5)
        if (mode === 'focus' || targeted) {
          for (let i = 0; i < idx.count; i += 3)
            if (table[Math.floor(uv.getX(idx.getX(i)) * 512)])
              keep.push(idx.getX(i), idx.getX(i + 1), idx.getX(i + 2))
          g.setIndex(new T.BufferAttribute(new Uint16Array(keep), 1))
        } else g.setIndex(idx)
      }
      c.needsUpdate = true
    }
  }
  layers.animate = (frame) => {
    if (!meshes.muscles.visible) return
    const c = meshes.muscles.geometry.attributes.color
    for (const b of batches) {
      const values = frame.highlights[b.side]
      const strength = values?.[b.base] ?? values?.default ?? 0
      if(heat)b.tint.setHex(frame.tensionColors?.[b.base] ?? 0xa4a7af)
      const { r, g, b: blue } = b.tint
      const red = heat ? r : r * (.92 + .34 * strength),
        green = heat ? g : g*1.14 + 0.105 * (1 - strength),
        sky = heat ? blue : blue*1.11 + 0.087 * (1 - strength)
      for (let n = 0; n < b.indices.length; n++) {
        const a = b.ao[n]
        c.setXYZ(b.indices[n], red * a, green * a, sky * a)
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
