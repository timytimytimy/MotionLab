import {readFileSync as read,writeFileSync as save} from 'node:fs'
import {execFileSync as exec} from 'node:child_process'
import {Scene} from 'three'
import {createSkeleton,parseGLB} from '../src/human/skeleton.js'
import {anatomy} from '../src/render/anatomy.js'

// The landmarks below correspond to the approved 2048 x 682 triptych only.
// Keep the private reference outside the repository.
const [reference,destination]=process.argv.slice(2)
if(!reference||!destination)throw Error('Usage: node scripts/build-portrait.mjs reference.webp output.glb')
const src=exec('convert',[reference,'-depth','8','rgb:-'],{maxBuffer:5000000})
if(src.length!==2048*682*3)throw Error('Expected 2048 x 682 RGB portrait sheet')
const model=JSON.parse(read('assets/athletic-head.json'))
const face=new Int16Array(Uint8Array.from(Buffer.from(model.position,'base64')).buffer)
const ids=new Uint16Array(Uint8Array.from(Buffer.from(model.indices,'base64')).buffer)
// Reuse the fallback's binding rather than embedding a second transform.
const raw=read('assets/human-muscle-rig.glb')
const asset=parseGLB(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length))
const scene=new Scene()
anatomy(scene,asset,createSkeleton(asset))
const base=scene.getObjectByName('mannequin-head').geometry
const orig=base.attributes.position.array,origNorm=base.attributes.normal.array
const N=face.length/3
const clamp=x=>Math.max(0,Math.min(1,x))
const S=(x,a,b)=>{const t=clamp((x-a)/(b-a));return t*t*(3-2*t)}
const G=(x,w)=>Math.exp(-(x*x)/(w*w))
const curve=(xs,ys)=>x=>{let k=1;while(k<xs.length-1&&xs[k]<x)k++
 return ys[k-1]+(ys[k]-ys[k-1])*(x-xs[k-1])/(xs[k]-xs[k-1])}
// Landmark curves in millimetres and source pixels.
const H=[640,649,664,680,694,702,716,729,745,755,764,776,790,805,820,830,846,860,875,885]
const frontY=curve(H,[527,514,477,438,408,389,360,341,305,279,257,230,196,159,120,95,60,31,10,6])
const profileY=curve(H,[527,517,475,441,406,389,359,341,305,279,257,232,193,154,120,96,60,34,11,7])
const sideEnd=curve(H,[1460,1460,1460,1460,1454,1448,1443,1433,1428,1427,1425,1430,1435,1439,1450,1465,1490,1519,1580,1650])
const sideMax=curve(H,[1900,1922,1931,1928,1938,1930,1921,1958,1924,1902,1894,1910,1906,1891,1882,1881,1907,1894,1833,1785])
const sideX=curve(H,[143,145,152,151,154,156,156,165,158,150,146,153,152,149,144,138,150,145,124,83])
const sideBack=curve(H,[75,55,25,5,-21,-25,-32,-38,-42,-44,-49,-50,-50,-47,-44,-40,-33,-19,15,40])
const frontW=curve(H,[48,82,121,137,144,146,148,150,152,153,152,151,149,147,142,140,130,110,83,42])
const hairW=curve(H,[160,160,160,152,155,158,162,168,177,183,193,202,209,211,212,209,200,176,150,95])
const skullW=curve(H,[23,36,53,61,65,66,68,68,69,69,69,69,68,66,65,65,56,45,34,17])
const capW=curve(H,[45,45,45,45,49,57,65,73,79,85,87,89,88,85,80,77,69,58,36,18])
const verts=[]
for(let i=0;i<N;i++){
 let j=3*i,x=face[j]*.008575,y=640+face[j+1]*.0115,z=face[j+2]*.01085-52,u=Math.abs(x)
 const hair=i>=18836,ear=!hair?S(u,63,75)*S(z,82,54):0
 // retain neck anchor, ears and eye line
 const dx=x*(hair?(.052*G(y-808,50)-.050*G(y-748,25)-.075*G(y-782,29)*S(z,33,82)):(-.064*G(y-666,23)*S(z,38,89)-.015*G(y-681,14)*G(z-75,23)+.014*G(y-739,17)))
 const dy=-8.6*ear+(!hair?4.1*G(y-663,18)*S(u,22,55)*S(z,4,76):0)
 const dz=hair?(11*G(y-775,39)*S(z,54,85)*S(u,42,64)-3*G(y-860,31)*S(z,100,140)):(2.7*G(y-663,17)*G(u,19)*S(z,110,140)+2.1*G(y-727,12)*G(u,10)*S(z,126,150)-1.6*G(y-712,20)*G(u-49,18)*S(z,94,130))
 const xyz=[orig[j]+dx*.00097,orig[j+1]+dy*.00098,orig[j+2]+dz*.000985]
 verts.push({x,y,z,hair,xyz,n:Array.from(origNorm.subarray(j,j+3))})
}
function sample(x,y){
 x=Math.min(2046,Math.max(0,x));y=Math.max(0,Math.min(680,y))
 const i=Math.floor(x),j=Math.floor(y),a=x-i,b=y-j,t=(j*2048+i)*3
 const c=[]
 for(let k=t;k<t+3;k++)c.push((src[k]*(1-a)+src[k+3]*a)*(1-b)+(src[k+6144]*(1-a)+src[k+6147]*a)*b)
 return c
}
const mix=(a,b,w)=>[a[0]+w*(b[0]-a[0]),a[1]+w*(b[1]-a[1]),a[2]+w*(b[2]-a[2])]
// Blend projections in head space, including mirrored and inferred surfaces.
function tex(x,y,z,hair){
 const u=Math.abs(x),v=frontY(y),q=profileY(y)
 const az=Math.atan2(u,z-45)
 const ear=S(u,61,74)*S(z,73,44)
 const k=S(u,42,66)
 let scale=2.336-.115*G(y-694,10)+.055*G(y-729,10)
 scale+=k*(frontW(y)/skullW(y)-scale)
 let fx=349+x*scale
 let fy=v-3.2*G(y-775,8)*G(u-19,16)+3*S(u,12,24)*G(y-693,9)
 let sx=1650+(z-42)*2.45
 const left=sideEnd(y),right=sideMax(y)
 if(z<42)sx=1650+(1650-left)*(z-42)/(42-sideBack(y))
 else sx=1650+(right-1650)*(z-42)/(sideX(y)-42)
 sx=Math.min(right-3,Math.max(left+4,sx))
 let f=sample(fx,fy)
 let side=sample(sx,q+14*S(z,80,56)*S(y,696,720))
 const near=sample(1108-1.91*u+1.55*(z-136),v)
 let out
 if(!hair){
   const eye=G(y-763,18)*G(u-30,17)
   let w=S(u,40,62)*S(z,70,103)*(1-eye)
   out=mix(f,near,w)
   let sw=Math.max(S(az,.90,1.46),S(z,113,62)*S(u,30,56))
   sw=Math.max(sw,ear,S(az,.56,1.10)*S(y,730,685))
   out=mix(out,side,sw)
   if(y<689)out=mix(out,sample(1915+(z-146)*1.80,q-2),.77*S(y,689,673)*S(az,.31,.85)*S(z,72,109))
   if(y<693)out=mix(out,[132,78,58],.46*S(y,692,666)*S(u,23,50)*S(z,37,94))
   if(y<702&&z<65)out=mix(out,[121,77,59],S(y,702,675)*S(z,65,31))
   if(y<714&&z<24)out=mix(out,[103,65,51],S(y,714,686)*S(z,24,8))
   if(y<701)out=mix(out,[101,58,45],S(z,90,41)*S(y,694,655)*.89)
   if(y>740&&z<125)out=mix(out,sample(1598+1.2*(z-80)-1.25*(u-67),q*.76+27),S(y,740,756)*S(u,51,67)*S(z,117,94)*.90)
 }else{
   const a=Math.atan2(x, z-49)
   const hv=Math.max(16,v)
   let fa=sample(349+2.40*x,hv)
   const tmp=sample(1617+1.55*(z-95)-1.15*(u-67)+.26*(q-215),q*.62+42+(u-67)*1.33)
   const sp=sample(sx-53*S(sx,1620,1820)*S(y,845,810),Math.max(20,q))
   const temple=S(az,.28,.93)*S(z,52,110)*S(y,856,810)
   fa=mix(fa,tmp,Math.max(S(fa[0]-fa[2],23,44)*S(fa[0],75,125),temple))
   out=mix(fa,sp,S(az,.48,1.13))
   out=mix(out,tmp,temple*.23)
   const bx=1574+x*1.40+.22*(y-750)+8*Math.sin(.062*y)
   const by=174-(y-765)*.92+10*Math.cos(x*.05)+.18*x
   const rear=sample(bx,by)
   out=mix(out,rear,Math.max(S(az,2.03,2.91),S(y,735,696)*S(z,51,11)))
   const lock=sample(1612+x*1.45+.32*z,155+(z-55)*.96-x*.21)
   out=mix(out,lock,Math.max(S(y,846,878)*S(z,141,88),S(y,860,880)*.92))
   if(y<836)out=mix(out,tmp,S(sx,1700,1755)*S(y,837,798)*S(az,.52,.80)*.67)
   out=mix(out,tmp,Math.max(S(out[0]-out[2],19,48)*S(out[0],72,117),S(az,.29,.78)*S(z,56,108)*S(y,848,817)*.65))
 }
 return out
}
const W=2048,buf=Buffer.alloc(W*W*3),mask=new Uint8Array(W*W),depth=new Float32Array(W*W).fill(-10000)
const faces=[],V=[],tables=new Map()
// Front, sides, crown, underside and nape occupy separate UV charts.
function uv(p,l){
 const {x,y,z}=p
 if(l===0)return [510+4*x,504-4*(y-759),z]
 if(l===1||l===2)return [1536+3.88*(z-54),(l===1?506:1518)-3.88*(y-761),l===1?-x:x]
 if(l===3)return [515+3.85*x,1520+4.1*(z-53),y]
 if(l===6)return [910+1.21*x,1570+1.27*(z-4),-y]
 if(l===4)return [108+1.5*x,1190+1.4*(z-83),-y]
 return [923+1.6*x,1180-1.7*(y-750),-z]
}
function raster(a,b,c,w,h,fn){
 const ax=a[0],ay=a[1],dx=b[0]-ax,dy=b[1]-ay,ex=c[0]-ax,ey=c[1]-ay,det=dx*ey-dy*ex
 if(Math.abs(det)<1e-10)return
 const l=Math.max(0,Math.floor(Math.min(ax,b[0],c[0]))),r=Math.min(w-1,Math.ceil(Math.max(ax,b[0],c[0])))
 const t=Math.max(0,Math.floor(Math.min(ay,b[1],c[1]))),bot=Math.min(h-1,Math.ceil(Math.max(ay,b[1],c[1])))
 for(let j=t;j<=bot;j++)for(let i=l;i<=r;i++){
  const u=((i-ax)*ey-(j-ay)*ex)/det,v=((j-ay)*dx-(i-ax)*dy)/det
  if(u>=-1e-6&&v>=-1e-6&&u+v<1.000001)fn(j*w+i,u,v,1-u-v)
 }
}
for(let i=0;i<ids.length;i+=3){
 const tri=Array.from(ids.subarray(i,i+3)),[a,b,c]=tri.map(k=>verts[k])
 const x=(a.x+b.x+c.x)/3,y=(a.y+b.y+c.y)/3,z=(a.z+b.z+c.z)/3
 const radius=Math.hypot(x/.79,z-48)
 let layer=!a.hair&&y<693&&z<39?6:y>839&&y-770>radius*.98?3:y<665&&z<110?4:z<4&&Math.abs(x)<48?5:z>65&&Math.abs(x)<(z-49)*.91?0:x<0?1:2
 const point=tri.map(k=>{
  let idx=layer*N+k
  if(!tables.has(idx)){
   let p=verts[k],s=uv(p,layer)
   if(s[0]<0||s[0]>W||s[1]<0||s[1]>W)throw Error('atlas '+layer+' '+s)
   tables.set(idx,V.length);V.push({...p,uv:s})
  }
  return tables.get(idx)
 })
 faces.push(...point)
 const [A,B,C]=point.map(k=>V[k].uv)
 raster(A,B,C,W,W,(j,u,v,w)=>{
  const d=w*A[2]+u*B[2]+v*C[2]
  if(d<depth[j])return
  const rgb=tex(a.x*w+b.x*u+c.x*v,a.y*w+b.y*u+c.y*v,a.z*w+b.z*u+c.z*v,a.hair)
  depth[j]=d;mask[j]=1
  for(let k=0;k<3;k++)buf[3*j+k]=Math.min(255,Math.max(0,Math.round(rgb[k])))
 })
}
// Pad chart borders for texture filtering.
for(let m=1;m<=10;m++){
 for(let i=W;i<mask.length-W;i++)if(!mask[i]){
  for(let n of [i-1,i+1,i-W,i+W])if(mask[n]&&mask[n]<=m){
   for(let k=0;k<3;k++)buf[3*i+k]=buf[3*n+k]
   mask[i]=m+1;break
  }
 }
}
const cv=(b,w,h,args)=>exec('convert',['-size',w+'x'+h,'-depth','8','rgb:-',...args],{input:b,maxBuffer:2e7})
const jpg=cv(buf,W,W,['-sampling-factor','4:4:4','-quality','95','jpeg:-'])

console.log(V.length,faces.length/3,jpg.length)
// Write a self-contained glTF 2 binary with a single unlit material.
const chunks=[],bufferViews=[],accessors=[]
let size=0
function add(b){
 let pad=(4-b.length%4)%4
 bufferViews.push({buffer:0,byteOffset:size,byteLength:b.length})
 chunks.push(b,Buffer.alloc(pad)); size+=b.length+pad;return bufferViews.length-1
}
function attr(data,type,n,idx=false){
 let a=idx?new Uint16Array(data):new Float32Array(data)
 if(a.some(x=>!Number.isFinite(x)))throw Error('bad attribute')
 let min=Array(n).fill(Infinity),max=Array(n).fill(-Infinity)
 a.forEach((x,i)=>{min[i%n]=Math.min(min[i%n],x);max[i%n]=Math.max(max[i%n],x)})
 accessors.push({bufferView:add(Buffer.from(a.buffer)),componentType:idx?5123:5126,type,min,max,count:a.length/n})
 return accessors.length-1
}
if(V.length>65535)throw Error()
const attributes={POSITION:attr(V.flatMap(p=>p.xyz),'VEC3',3),NORMAL:attr(V.flatMap(p=>p.n),'VEC3',3),TEXCOORD_0:attr(V.flatMap(p=>[(p.uv[0]+.5)/W,(p.uv[1]+.5)/W]),'VEC2',2)}
const indices=attr(faces,'SCALAR',1,true),im=add(jpg)
const gltf={asset:{version:'2.0',generator:'MotionLab Portrait Study'},scene:0,scenes:[{nodes:[0]}],nodes:[{mesh:0,name:'MotionLab_Head'}],meshes:[{primitives:[{attributes,material:0,indices}]}],extensionsUsed:['KHR_materials_unlit'],materials:[{name:'Portrait',extensions:{KHR_materials_unlit:{}},pbrMetallicRoughness:{baseColorTexture:{index:0},metallicFactor:0,roughnessFactor:1},doubleSided:true}],images:[{bufferView:im,mimeType:'image/jpeg'}],textures:[{source:0}],accessors,bufferViews,buffers:[{byteLength:size}]}
const json=JSON.stringify(gltf),js=Buffer.from(json+' '.repeat((4-json.length%4)%4))
const hdr=(...xs)=>Buffer.from(new Uint32Array(xs).buffer)
save(destination,Buffer.concat([hdr(0x46546c67,2,28+js.length+size,js.length,0x4e4f534a),js,hdr(size,0x004e4942),...chunks]))
