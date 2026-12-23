import {elbowPaths} from './elbow-path.js'
import {BufferAttribute,MathUtils,Vector3} from 'three'

// Specific to the human-muscle-rig bind pose. None of these indices, weights
// or drawing vertices are written back to the GLB or the motion skeleton.
const groups=new Set([
  'anconeus','brachioradialis','supinator','pronator_teres','pronator_quadratus',
  'flexor_carpi_radialis','flexor_carpi_ulnaris','palmaris_longus',
  'flexor_digitorum_superficialis','flexor_digitorum_profundus','flexor_pollicis_longus',
  'extensor_carpi_radialis_longus','extensor_carpi_radialis_brevis',
  'extensor_digitorum','extensor_carpi_ulnaris','thumb_extensors'
])
const {smoothstep:ramp}=MathUtils
function writeSkin(w,b,i,weights){
  const top=Array.from(weights).sort((a,b)=>b[1]-a[1]).slice(0,4)
  const total=top.reduce((sum,pair)=>sum+pair[1],0)
  for(let k=0;k<4;k++){
    b.setComponent(i,k,top[k]?.[0]??0)
    w.setComponent(i,k,(top[k]?.[1]??0)/total)
  }
}

// Bisect long edges before skinning, not after. A shared edge must use the
// same extra vertex on both sides, including along the refinement boundary.
function refine(g,labels){
  const {position:p,normal:n,palette}=g.attributes
  const edges=new Map(),pairs=[],faces=[]
  const point=new Vector3(),normal=new Vector3(),delta=new Vector3()
  function midpoint(a,b){
    if(Math.min(p.getY(a),p.getY(b))<.825)return -1
    const key=Math.min(a,b)*p.count+Math.max(a,b)
    if(edges.has(key))return edges.get(key)
    delta.fromBufferAttribute(p,b).sub(point.fromBufferAttribute(p,a))
    if(delta.lengthSq()<.010**2)return -1
    edges.set(key,p.count+pairs.length)
    pairs.push([a,b])
    return edges.get(key)
  }
  const limits=[],side=new Vector3(),cross=new Vector3()
  const indices=g.index.array
  for(let i=0;i<indices.length;i+=3){
    const a=indices[i],b=indices[i+1],c=indices[i+2]
    if(!labels.has(Math.floor(palette.getX(a)*512))){faces.push(a,b,c);continue}
    const x=midpoint(a,b),y=midpoint(b,c),z=midpoint(c,a)
    // Limit the bulge on thin triangles by the smaller adjacent altitude.
    if(x>=0||y>=0||z>=0){
      point.fromBufferAttribute(p,a)
      side.fromBufferAttribute(p,b).sub(point)
      delta.fromBufferAttribute(p,c).sub(point)
      const area=cross.crossVectors(side,delta).length()
      const longest=Math.max(side.length(),delta.length(),side.distanceTo(delta))
      const limit=.09*area/longest
      for(const v of [x,y,z])if(v>=0)limits[v-p.count]=Math.min(limits[v-p.count]??.0012,limit)
    }
    if(x>=0&&y>=0&&z>=0)faces.push(a,x,z,x,b,y,y,c,z,x,y,z)
    else if(x>=0&&y>=0)faces.push(a,x,c,x,b,y,x,y,c)
    else if(y>=0&&z>=0)faces.push(b,y,a,y,c,z,y,z,a)
    else if(z>=0&&x>=0)faces.push(c,z,b,z,a,x,z,x,b)
    else if(x>=0)faces.push(a,x,c,x,b,c)
    else if(y>=0)faces.push(b,y,a,y,c,a)
    else if(z>=0)faces.push(c,z,b,z,a,b)
    else faces.push(a,b,c)
  }
  for(const [key,attr] of Object.entries(g.attributes)){
    const data=new attr.array.constructor((p.count+pairs.length)*attr.itemSize)
    data.set(attr.array)
    g.setAttribute(key,new BufferAttribute(data,attr.itemSize,attr.normalized))
  }
  g.setIndex(faces)
  const out=g.attributes,w=out.skinWeight,bones=out.skinIndex
  const na=new Vector3(),nb=new Vector3()
  for(const [j,[a,b]] of pairs.entries()){
    const i=p.count+j
    delta.fromBufferAttribute(p,b).sub(point.fromBufferAttribute(p,a))
    na.fromBufferAttribute(n,a);nb.fromBufferAttribute(n,b)
    normal.addVectors(na,nb).normalize()
    // Bounded cubic edge midpoint using the two tangent planes.
    point.addScaledVector(delta,.5)
    const correction=na.multiplyScalar(-delta.dot(na)/8).addScaledVector(nb,delta.dot(nb)/8)
    point.add(correction.clampLength(0,limits[j]))
    out.position.setXYZ(i,point.x,point.y,point.z)
    out.normal.setXYZ(i,normal.x,normal.y,normal.z)
    out.palette.setXY(i,palette.getX(a),(palette.getY(a)+palette.getY(b))*.5)
    const weights=new Map()
    for(const v of [a,b])for(let k=0;k<4;k++){
      const id=bones.getComponent(v,k)
      weights.set(id,(weights.get(id)??0)+w.getComponent(v,k))
    }
    writeSkin(w,bones,i,weights)
  }
}

export function refineForearms(g,meta){
  const labels=new Map(meta.structures.filter(s=>groups.has(s.base)).map(s=>[s.cell,s]))
  refine(g,labels)
  return labels
}

export function fitForearms(g,meta,rig){
  const sides={}
  for(const side of ['l','r']){
    const ids=['upper_arm','forearm_ease1','forearm','radius_ease1','radius_ease2','radius']
      .map(key=>rig.skeleton.bones.indexOf(rig.bones[key+'_'+side]))
    if(ids.includes(-1))return
    const origin=name=>new Vector3(...meta.joints.find(j=>j.name===name+'_'+side).position)
    const elbow=origin('forearm'),axis=origin('hand').sub(elbow)
    axis.divideScalar(axis.lengthSq())
    sides[side]={elbow,axis,ids}
  }
  const labels=refineForearms(g,meta)
  const {position,palette,skinIndex:b,skinWeight:w}=g.attributes
  const origins=new Map()
  for(const [cell,m] of labels){
    const a=m.attachments[0]
    const side=sides[m.side==='left'?'l':'r']
    const {axis,elbow}=side
    const p=new Vector3(...meta.joints.find(j=>j.name===a.joint).position).add(new Vector3(...a.offset)).sub(elbow)
    origins.set(cell,{p,t:p.dot(axis),side})
  }
  const point=new Vector3()
  for(let i=0;i<position.count;i++){
    const muscle=labels.get(Math.floor(palette.getX(i)*512))
    if(!muscle)continue
    const {elbow,axis,ids}=sides[muscle.side==='left'?'l':'r']
    const t=point.fromBufferAttribute(position,i).sub(elbow).dot(axis)
    if(t<-.35||t>.95)continue
    const weights=new Map(),d=[0,0,0,0,0,0]
    for(let k=0;k<4;k++){
      const id=b.getComponent(i,k),slot=ids.indexOf(id)
      if(slot<0){if(w.getComponent(i,k)>0)weights.set(id,w.getComponent(i,k))}
      else d[slot]+=w.getComponent(i,k)
    }
    // Separate elbow flexion from forearm roll. Spread the transition across
    // the long muscle bellies instead of folding at one row of vertices.
    const {p,t:start}=origins.get(muscle.cell)
    const lo=Math.max(-.35,Math.min(-.14,start-.03))
    const flow=ramp(t,lo,.205),middle=2.4*flow*(1-flow)
    const protect=ramp(point.distanceTo(p),.006,.032)
    if(!protect)continue
    const mix=protect*ramp(t,-.36,-.32)*(1-ramp(t,.16,.36))
    const total=d[0]+d[1]+d[2]
    d[0]+=mix*((1-flow)*(1-middle)*total-d[0])
    d[1]+=mix*(middle*total-d[1])
    d[2]+=mix*(flow*(1-middle)*total-d[2])
    // Leave the anconeus on the ulna. Fade back to the authored wrist skin.
    const ulnar=muscle.base.endsWith('carpi_ulnaris')
    const roll=muscle.base==='anconeus'?0:ulnar?3*ramp(t,.35,.98)
      :3*(.75*ramp(t,.11,.97)+.25*Math.max(0,t))
    const blend=protect*ramp(t,.03,.33)*(1-ramp(t,.72,.95))
    const mass=d[2]+d[3]+d[4]+d[5]
    for(let j=2;j<6;j++){
      const share=Math.max(0,1-Math.abs(j-2-roll))
      d[j]+=blend*(share*mass-d[j])
    }
    for(let j=0;j<6;j++)if(d[j]>0)weights.set(ids[j],d[j])
    writeSkin(w,b,i,weights)
  }
  return elbowPaths(g,labels,origins,rig)
}
