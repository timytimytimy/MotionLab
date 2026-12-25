// The elastic, free girdle distribution is the first choice. If muscle
// limits bind, redistribute only between these same rib stations. Each
// admissible change preserves both resultant forces and the net moment.
export function ribFreedom(bearings){
 const sites=bearings.flatMap(({site},j)=>site?[{...site,j}]:[])
 if(!sites.length)return
 const columns=sites.flatMap(p=>[[p,1,0],[p,0,1]])
 const work=(p,y,z,at)=>y*(p.z-at.z)-z*(p.y-at.y)
 const balance=[columns.map(([,y])=>y),columns.map(([,,z])=>z),
  columns.map(([p,y,z])=>p.z*y-p.y*z)]
 const cost=columns.map(([p])=>1/p.stiffness)
 const transfers=bearings.map(({site,angle},j)=>{
  const changes=columns.map(([p,y,z])=>site&&p.j>=j?
   [y,z,work(p,y,z,site),y*Math.cos(angle)+z*Math.sin(angle)]:[0,0,0,0])
  return [0,1,2,3].map(k=>changes.map(v=>v[k]))
 })
 const local=(j,x)=>{
  const k=sites.findIndex(p=>p.j===j)
  return k<0?[0,0]:x.slice(2*k,2*k+2)
 }
 return {cost,balance,transfers,local}
}

export function ribUpdate(cut,delta){
 if(!delta||!cut.rib)return cut
 const [fy,fz,moment,down,back]=delta
 return {...cut,fy:cut.fy+fy,fz:cut.fz+fz,moment:cut.moment+moment,
  rib:{...cut.rib,down:cut.rib.down+down,back:cut.rib.back+back,
   deltaDown:down,deltaBack:back}}
}
