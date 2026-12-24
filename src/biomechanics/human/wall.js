import wall from './wall.json' with {type:'json'}

// Virtual work for unit transverse strain, fixed cylinder height.
// Existing paths already generate cut moments. Only insert missing paths,
// before the shared limb actuators, preserving all previous actuator IDs.
export function addWall(rows,paths,get,size,pelvis,air){
 const arms=[]
 for(const [k,[family,index,,cap]] of wall.keys.entries()){
  const at=l=>get.interpolate(wall.data,d=>d[k][l])
  const j=index<0?paths.caps.length:index
  arms[j]=size*at(0)
  if(index>=0){
   if(paths.groups[j]!==family||Math.abs(paths.caps[j]-cap)>1e-4)throw Error('腹壁路径不匹配')
   continue
  }
  paths.caps.push(cap)
  paths.groups.push(family)
  rows.forEach((r,i)=>{
   const a=at(2+i*3),b=at(3+i*3),c=Math.cos(r.angle-pelvis),s=Math.sin(r.angle-pelvis)
   r.arms.splice(j,0,size*at(1+i*3))
   r.ant.splice(j,0,c*a-s*b)
   r.sup.splice(j,0,s*a+c*b)
  })
 }
 return {arms,target:air.pressurePa*2*Math.PI*.1**2*.3303*size**3}
}
