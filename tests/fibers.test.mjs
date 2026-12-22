import { test } from 'node:test'
import assert from 'node:assert/strict'
import {fiberUV,fiberSurface} from '../src/shared/fibers.js'
import {readFileSync} from 'node:fs'
import {parseGLB} from '../src/motions/bench/solver.js'
import meta from '../assets/human-muscle-rig.json' with {type:'json'}
test('全部肌肉顶点可映射纤维纹理，左右方向对称',()=>{
const raw=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
const {buffer,gltf,offset}=parseGLB(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength))
const m=gltf.meshes[0].primitives.find(p=>p.extras.layer==='muscles')
const get=i=>new Float32Array(buffer,offset+gltf.bufferViews[gltf.accessors[i].bufferView].byteOffset)
const pos=get(m.attributes.POSITION),pal=get(m.attributes.TEXCOORD_0)
const cells=Object.fromEntries(meta.structures.map(a=>[a.cell,a.base]))
for(const p of meta.patches) cells[p.cell]=p.covering.replace(/_[lr]$/,'')
for(let i=0;i<gltf.accessors[m.attributes.POSITION].count;i++){
const cell=Math.floor(pal[2*i]*512),x=pos[3*i],y=pos[3*i+1],z=pos[3*i+2]
const uv=fiberUV(cells[cell],x,y,z,cell)
assert.ok(uv.every(Number.isFinite))
assert.deepEqual(uv,fiberUV(cells[cell],-x,y,z,cell))
}
})
test('肌纤维贴图在远景平滑收敛，近景纵向连贯',()=>{
const {levels,size}=fiberSurface()
const l=levels[0]
let across=0,along=0
for(let i=0;i<l.length-size;i++){
across+=Math.abs(l[i]-l[i+1])
along+=Math.abs(l[i]-l[i+size])
}
assert.ok(across>2*along)
assert.equal(levels.at(-1).length,1)
assert.ok(levels.at(-1)[0]>.55&&levels.at(-1)[0]<.8)
})
