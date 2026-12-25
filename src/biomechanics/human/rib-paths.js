import rib from './rib.json' with {type:'json'}

// Fixed membership by signed neutral arm. Preserve each group's integrated
// force and moment for equal activations, including when a path changes sign.
export function splitRibs(rows,atlas,sample,size,pelvis){
 const caps=atlas.caps.slice(),groups=atlas.groups.slice()
 for(const [i,index] of rib.indices.entries()){
  const level=6+i
  const theta=rows[level].angle-pelvis
  for(const direction of [0,1]){
   const j=direction?caps.length:index
   if(direction){
    groups.push(6)
    for(const row of rows){row.arms.push(0);row.ant.push(0);row.sup.push(0)}
   }
   const [c,m,x,y]=[0,1,2,3].map(k=>sample.interpolate(rib.data,a=>a[direction][i][k]))
   caps[j]=c
   const r=rows[level]
   r.arms[j]=size*m/c
   r.ant[j]=(Math.cos(theta)*x-Math.sin(theta)*y)/c
   r.sup[j]=(Math.sin(theta)*x+Math.cos(theta)*y)/c
  }
 }
 return {caps,groups}
}
