// CPU fallback for browsers without WebGL2. Orthographic rasterization with a
// depth buffer, sharing the same skeleton, skinned meshes, colors and camera.
import {fiberSurface} from './fibers.js'
import { Matrix4, Vector3 } from 'three'
export function canvasRenderer(canvas) {
  const ctx = canvas.getContext('2d'),
    proj = new Matrix4(),
    mvp = new Matrix4()
  const sun = new Vector3(-0.45, 0.8, 0.38).normalize()
  const buffers = new WeakMap(),
    v = new Vector3()
  const lut = Uint8Array.from({ length: 4096 }, (_, i) =>
    Math.round(Math.min(255, 255 * Math.pow(i / 2048, 1 / 2.2))),
  )
  const eye=new Vector3(),half=new Vector3()
  const {levels,size}=fiberSurface()
  let w, h, im, depth, pixels, backdrop
  function setSize(width, height) {
    const ratio = Math.min(1.5, Math.max(1, devicePixelRatio), 1250 / width)
    w = canvas.width = Math.floor(width * ratio)
    h = canvas.height = Math.floor(height * ratio)
    backdrop=null
    depth = new Float32Array(w * h)
    im = ctx.createImageData(w, h)
    pixels = new Uint32Array(im.data.buffer)
  }
  function mesh(obj) {
    const g = obj.geometry,
      attr = g.attributes
    const { position, normal, skinIndex, skinWeight, color } = attr
    if (!position || !normal || obj.material.userData.skipCanvas) return
    const p = position.array,
      n = normal.array,
      idx = g.index?.array
    let pts = buffers.get(g)
    if (!pts) {
      pts = new Float32Array(position.count * 7)
      buffers.set(g, pts)
    }
    mvp.multiplyMatrices(proj, obj.matrixWorld)
    const mat = mvp.elements
    const bm = obj.skeleton?.boneMatrices,
      inds = skinIndex?.array,
      wt = skinWeight?.array
    const base = obj.material.map?.userData.canvasTint ?? obj.material.color
    const edge=attr.attachment?.array
    const uv = (bm || obj.material.userData.tendon) && obj.material.bumpMap ? attr.uv.array : null
    const rgba=obj.material.map?.userData.canvasRGBA ? obj.material.map.image : null
    const ca = color?.array
    for (let i = 0, k = 0; i < position.count; i++, k += 7) {
      const j = i * 3
      let x = p[j],
        y = p[j + 1],
        z = p[j + 2],
        nx = n[j],
        ny = n[j + 1],
        nz = n[j + 2]
      if (bm) {
        let X = 0,
          Y = 0,
          Z = 0,
          N = 0,
          M = 0,
          L = 0
        for (let s = 4 * i; s < 4 * i + 4; s++) {
          const b = 16 * inds[s],
            u = wt[s]
          if (!u) continue
          X += u * (bm[b] * x + bm[b + 4] * y + bm[b + 8] * z + bm[b + 12])
          Y += u * (bm[b + 1] * x + bm[b + 5] * y + bm[b + 9] * z + bm[b + 13])
          Z += u * (bm[b + 2] * x + bm[b + 6] * y + bm[b + 10] * z + bm[b + 14])
          N += u * (bm[b] * nx + bm[b + 4] * ny + bm[b + 8] * nz)
          M += u * (bm[b + 1] * nx + bm[b + 5] * ny + bm[b + 9] * nz)
          L += u * (bm[b + 2] * nx + bm[b + 6] * ny + bm[b + 10] * nz)
        }
        x = X
        y = Y
        z = Z
        nx = N
        ny = M
        nz = L
      } else {
        v.set(nx, ny, nz).transformDirection(obj.matrixWorld)
        nx = v.x
        ny = v.y
        nz = v.z
      }
      pts[k] = (1 + mat[0] * x + mat[4] * y + mat[8] * z + mat[12]) * 0.5 * w
      pts[k + 1] =
        (1 - mat[1] * x - mat[5] * y - mat[9] * z - mat[13]) * 0.5 * h
      pts[k + 2] = mat[2] * x + mat[6] * y + mat[10] * z + mat[14]
      const inv=bm ? 1/(Math.sqrt(nx*nx+ny*ny+nz*nz)||1) : 1
      const light = (nx * sun.x + ny * sun.y + nz * sun.z)*inv
      const rim=1-Math.min(1,Math.abs((nx*eye.x+ny*eye.y+nz*eye.z)*inv))
      const shine=Math.max(0,(nx*half.x+ny*half.y+nz*half.z)*inv)
      pts[k + 3] = bm ?
        .46 + .70*Math.max(0,light) + .30*Math.max(0,-ny*inv)+
        .25*Math.max(0,(nx-nz)*inv)+.24*rim**3+.11*shine**9 :
        .49+.72*Math.max(0,light)+.25*Math.max(0,-ny)+.19*Math.max(0,nx-nz)
      pts[k + 4] = ca ? ca[j] : base.r
      pts[k + 5] = ca ? ca[j + 1] : base.g
      pts[k + 6] = ca ? ca[j + 2] : base.b
    }
    const count = Math.min(g.drawRange.count,idx ? idx.length : position.count)
    const xray=obj.material.userData.coreLayer
    const surface=xray||obj.material.userData.surface
    const alpha=obj.material.opacity
    for (let i = 0; i < count; i += 3) {
      const a = (idx ? idx[i] : i) * 7,
        b = (idx ? idx[i + 1] : i + 1) * 7,
        c = (idx ? idx[i + 2] : i + 2) * 7
      const ax = pts[a],
        ay = pts[a + 1],
        bx = pts[b],
        by = pts[b + 1],
        cx = pts[c],
        cy = pts[c + 1]
      const x0 = Math.max(0, Math.ceil(Math.min(ax, bx, cx))),
        x1 = Math.min(w - 1, Math.floor(Math.max(ax, bx, cx)))
      if (x1 < x0) continue
      const y0 = Math.max(0, Math.ceil(Math.min(ay, by, cy))),
        y1 = Math.min(h - 1, Math.floor(Math.max(ay, by, cy)))
      if (y1 < y0) continue
      const det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
      if (Math.abs(det) < 1e-6) continue
      const ux = (cy - ay) / det,
        uy = (ax - cx) / det,
        vx = (ay - by) / det,
        vy = (bx - ax) / det
      const az = pts[a + 2],
        dz = pts[b + 2] - az,
        ez = pts[c + 2] - az
      const r = pts[a + 4] * 2048,
        gc = pts[a + 5] * 2048,
        bc = pts[a + 6] * 2048
      const l = pts[a + 3],
        dl = pts[b + 3] - l,
        el = pts[c + 3] - l
      const dr=pts[b+4]*2048-r,er=pts[c+4]*2048-r,
        dg=pts[b+5]*2048-gc,eg=pts[c+5]*2048-gc,
        db=pts[b+6]*2048-bc,eb=pts[c+6]*2048-bc
      let U,V,dU,dV,eU,eV,tex,mask,width,A,dA,eA
      const coords=rgba ? attr.uv.array : uv
      if(coords){
        const ia=(a/7)*2,ib=(b/7)*2,ic=(c/7)*2
        if(edge){
          A=edge[a/7]/255;dA=edge[b/7]/255-A;eA=edge[c/7]/255-A
        }
        U=coords[ia];V=coords[ia+1]
        dU=coords[ib]-U; eU=coords[ic]-U;dV=coords[ib+1]-V;eV=coords[ic+1]-V
      }
      if(uv){
        const footprint=Math.max(Math.abs(dU*ux+eU*vx),Math.abs(dU*uy+eU*vy),.18*Math.abs(dV*ux+eV*vx),.18*Math.abs(dV*uy+eV*vy))
        const lod=Math.min(levels.length-1,Math.max(0,Math.round(Math.log2(size*footprint)-.62)))
        tex=levels[lod];width=size>>lod;mask=width-1
      }
      for (let y = y0; y <= y1; y++) {
        let u = (x0 - ax) * ux + (y - ay) * uy,
          vv = (x0 - ax) * vx + (y - ay) * vy
        for (let x = x0, q = y * w + x; x <= x1; x++, q++, u += ux, vv += vx) {
          if (u < -0.00001 || vv < -0.00001 || u + vv > 1.00001) continue
          const z = az + dz * u + ez * vv
          if (z >= depth[q] && (xray || obj.renderOrder < 8)) continue
          depth[q] = z
          if(rgba){
            // Orthographic UVs, baked sRGB lighting. No muscle shading on the face.
            pixels[q]=sampleRGBA(rgba,U+dU*u+eU*vv,V+dV*u+eV*vv)
            continue
          }
          let f = l + dl * u + el * vv, silk=0
          if(uv){
            const X=(U+dU*u+eU*vv)*width-.5,Y=(V+dV*u+eV*vv)*width-.5
            const ix=Math.floor(X),iy=Math.floor(Y),tx=X-ix,ty=Y-iy
            const l0=ix&mask,l1=(ix+1)&mask,row=(iy&mask)*width,row2=((iy+1)&mask)*width
            const tone=(tex[row+l0]*(1-tx)+tex[row+l1]*tx)*(1-ty)+(tex[row2+l0]*(1-tx)+tex[row2+l1]*tx)*ty
            if(edge && tone>.76){
              const w=A+u*dA+vv*eA
              const weight=8.8*w*(1-w)*(tone-.76)
              silk=2048*f*weight
              f*=1-weight
            }
            f*=tone
          }
          const shaded =
            0xff000000 |
            (lut[Math.min(4095, ((bc+u*db+vv*eb) * f+silk*.82) | 0)] << 16) |
            (lut[Math.min(4095, ((gc+u*dg+vv*eg) * f+silk*.89) | 0)] << 8) |
            lut[Math.min(4095, ((r+u*dr+vv*er) * f+silk*.94) | 0)]
          pixels[q]=surface ? blendSurface(backdrop[q],shaded,alpha) : shaded
        }
      }
    }
  }
  function line(obj) {
    const p = obj.geometry.attributes.position
    ctx.beginPath()
    ctx.lineWidth = obj.isLineSegments ? 1 : 1.7
    ctx.strokeStyle = '#' + obj.material.color.getHexString()
    ctx.globalAlpha = obj.material.opacity
    ctx.setLineDash(obj.material.isLineDashedMaterial ? [6, 5] : [])
    mvp.multiplyMatrices(proj, obj.matrixWorld)
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i).applyMatrix4(mvp)
      const x = w * 0.5 * (1 + v.x),
        y = h * 0.5 * (1 - v.y)
      if (!i || (obj.isLineSegments && i % 2 === 0)) ctx.moveTo(x, y)
      else ctx.lineTo(x, y)
    }
    ctx.stroke()
  }
  return {
    setPixelRatio() {},
    setSize,
    render(scene, cam) {
      if (!im) return
      scene.updateMatrixWorld()
      cam.updateMatrixWorld()
      eye.setFromMatrixColumn(cam.matrixWorld,2).normalize()
      half.copy(eye).add(sun).normalize()
      proj.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)
      depth.fill(Infinity)
      pixels.fill(0)
      const lines = [],surfaces=[],core=[]
      scene.traverseVisible((o) => {
        if (o.isMesh) {
          o.skeleton?.update()
          if(o.material.userData.coreLayer)core.push(o)
          else if(o.material.userData.surface)surfaces.push(o)
          else mesh(o)
        }
        if (o.isLine) lines.push(o)
      })
      // Reuse the opaque background even if a closer surface supersedes a fragment.
      if(surfaces.length){
        backdrop??=new Uint32Array(pixels.length)
        backdrop.set(pixels)
        for(const surface of surfaces)mesh(surface)
      }
      // Resolve the nearest fragment of each deep structure independently.
      let order=-1
      for(const item of core.sort((a,b)=>a.renderOrder-b.renderOrder)){
        if(order!==item.renderOrder){
          order=item.renderOrder
          backdrop??=new Uint32Array(pixels.length)
          backdrop.set(pixels)
          depth.fill(Infinity)
        }
        mesh(item)
      }
      ctx.putImageData(im, 0, 0)
      for (const l of lines) {
        ctx.globalCompositeOperation = l.isLineSegments
          ? 'destination-over'
          : 'source-over'
        line(l)
      }
      ctx.globalCompositeOperation = 'source-over'
    },
  }
}


// Opaque pixels and transparent canvas background use unpremultiplied RGBA.
export function blendSurface(under,over,alpha){
  if(!alpha)return under
  if(!(under>>>24))return ((over&0xffffff)|(Math.round(alpha*255)<<24))>>>0
  const u=1-alpha
  const r=Math.round((over&255)*alpha+(under&255)*u)
  const g=Math.round(((over>>8)&255)*alpha+((under>>8)&255)*u)
  const b=Math.round(((over>>16)&255)*alpha+((under>>16)&255)*u)
  return (0xff000000|(b<<16)|(g<<8)|r)>>>0
}

function sampleRGBA({data,width,height},u,v){
  const x=Math.max(0,Math.min(width-1,u*width-.5))
  const y=Math.max(0,Math.min(height-1,v*height-.5))
  const i=Math.floor(x),j=Math.floor(y),fx=x-i,fy=y-j
  const a=(i+j*width)*4,b=i+1<width?a+4:a,d=j+1<height?width*4:0
  let pixel=0xff000000
  for(let c=0;c<3;c++){
    const top=data[a+c]*(1-fx)+data[b+c]*fx
    const bottom=data[a+d+c]*(1-fx)+data[b+d+c]*fx
    pixel|=Math.round(top*(1-fy)+bottom*fy)<<(8*c)
  }
  return pixel
}
