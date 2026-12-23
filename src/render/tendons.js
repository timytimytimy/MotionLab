import profiles from '../../assets/tendon-profiles.json' with {type:'json'}

// Each profile returns the separate contributions of the two asset path ends.
// Dimensions refer to the bind pose in mm, not measured tissue lengths.
function rise(a,b,x){
  const t=Math.max(0,Math.min(1,(x-a)/(b-a)))
  return t*t*(3-2*t)
}
const fall=(a,b,x)=>1-rise(a,b,x)
const shapes={
  tips:({from,to},a,b,g=1)=>[g*fall(.32*a,a,from),g*fall(.32*b,b,to)],
  distal:({y,from},a,b,c)=>[fall(.28*c,c,from),fall(a,b,y)],
  insert:({from,to},a,b,c,d)=>[fall(a,b,from),fall(c,d,to)],
  arm:({y},a,b,c,d)=>[rise(a,b,y),fall(c,d,y)],
  edge:(p,axis,a,b,g)=>[0,g*rise(a,b,p[axis])],
  sternal:({from,to,edge,y},a,b,c,d,e,f,g,h,i,j)=>[
    Math.max(.82*fall(a,b,from),fall(e,f,edge)*rise(g,h,y)*fall(i,j,y)),fall(c,d,to)],
  minor:({z,to},a,b,c,d)=>[.73*rise(c,d,z),fall(a,b,to)],
  lat:({x,y,from,to},a,b,c,d,e,f)=>[.86*Math.max(fall(c,d,x)*fall(e,f,y),fall(9,30,from)),fall(a,b,to)],
  spine:({x,to},a,b,c,d)=>[.84*fall(a,b,x),fall(c,d,to)],
  abdomen:({y},a,b,c,d)=>[fall(a,b,y),.78*rise(c,d,y)],
  spinal:({y,to},a,b,c)=>[fall(a,b,y),fall(.28*c,c,to)],
  external:({x,z,from},a,b,c,d,e,f)=>[Math.max(.68*fall(e,f,from),.87*fall(a,b,x)*rise(c,d,z)),0],
  oblique:({x,z,from},a,b,c,d,e,f)=>[.68*fall(e,f,from),.87*fall(a,b,x)*rise(c,d,z)],
  glute:({x,y,from,to},a,b,c,d,e,f)=>[.65*Math.max(fall(c,d,x)*rise(e,f,y),fall(8,28,from)),fall(a,b,to)],
  knee:({x,y,from},a,b,c,d,e)=>[.67*fall(12,39,from),fall(a,b,y)*fall(c,d,Math.abs(x-e))],
  foot:({z,from},a,b,c,d)=>[fall(c,d,from),.83*rise(a,b,z)]
}
// Direct muscular contacts do not receive a white tendon cap.
const gain={direct:0,short:.86,fan:1,cord:1,sheet:.94,common:1}
const abs=Math.abs
// Lower envelope of the medial border, allowing slight slope between rows.
function sternalBorder(points){
  const rows=new Map()
  for(const {x,y} of points){
    const row=Math.round(y)
    rows.set(row,Math.min(rows.get(row)??Infinity,x))
  }
  for(const p of points){
    let inner=p.x
    for(const [y,x] of rows)inner=Math.min(inner,x+.52*abs(p.y-y))
    p.edge=p.x-inner+p.fray*.49
  }
}

export function buildTendonMask(geometry,meta){
  const {position,palette}=geometry.attributes
  const mask=new Uint8Array(position.count)
  const joints=new Map(meta.joints.map(j=>[j.name,j.position]))
  const point=a=>a && a.offset.map((v,i)=>1000*(v+joints.get(a.joint)[i]))
  const ids=new Map(), cells=new Map()
  for(const s of meta.structures){
    if(s.layer!=='muscles'||!profiles[s.base])continue
    const entry={base:s.base,start:point(s.attachments?.[0]),end:point(s.attachments?.at(-1)),points:[]}
    ids.set(s.id,entry)
    cells.set(s.cell,entry)
  }
  for(const p of meta.patches)cells.set(p.cell,ids.get(p.covering))
  for(let i=0;i<position.count;i++){
    const entry=cells.get(Math.floor(palette.getX(i)*512))
    if(!entry)continue
    const X=1000*position.getX(i),x=abs(X),y=1000*position.getY(i),z=1000*position.getZ(i)
    const fray=2.6*Math.sin(x*.35+z*.17+y*.029)+1.6*Math.sin(z*.53-x*.19)
    const distance=v=>v?Math.hypot(X-v[0],y-v[1],z-v[2])+fray:Infinity
    entry.points.push({i,x,y:y+fray,z,fray,from:distance(entry.start),to:distance(entry.end)})
  }
  for(const {base,points} of ids.values()){
    const {profile:[kind,...params],start,end}=profiles[base]
    if(kind==='sternal')sternalBorder(points)
    const shade=shapes[kind]
    for(const p of points){
      const [a,b]=shade(p,...params)
      mask[p.i]=Math.round(255*Math.max(gain[start[0]]*a,gain[end[0]]*b))
    }
  }
  return mask
}
