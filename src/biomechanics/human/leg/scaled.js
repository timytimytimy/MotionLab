import {fibers} from './fiber.js'
import {deepHip} from './deep.js'
import table from './scaling.json' with {type:'json'}
import atlas from './physiology.json' with {type:'json'}
if(table.source!==atlas.sha256)throw Error('个体路径数据版本不匹配')
function mix(grid,v){
 const t=Math.max(0,Math.min(grid.length-1,(v-grid[0])/(grid[1]-grid[0])))
 const lo=Math.min(grid.length-2,Math.floor(t))
 return [[lo,1-(t-lo)],[lo+1,t-lo]]
}
const kneeGrid=table.patella.map((_,i)=>i)
const patella=['recfem','vasint','vaslat','vasmed']
export function scaledLeg(leg,q,s){
 const {thigh:f,hip,shin,h}=s
 const delta=[hip-f,shin-f,h-f]
 const factors={pelvis:hip,femur:f,tibia:shin,patella:shin,torso:hip}
 const points={}
 let i=0,kneeOffset=0
 for(const [b,{indices,names}] of atlas.blocks.entries()){
  let weights=[[0,1]]
  for(const a of indices){
   const grid=table.grids[a]
   weights=weights.flatMap(([n,w])=>mix(grid,q[a]).map(([j,v])=>[n*grid.length+j,w*v]))
  }
  for(const [j,name] of names.entries()){
   points[name]=table.points[name].map(([bone,...v])=>[bone,...v.map(x=>x*(factors[bone.split('_')[0]]??h))])
   const adjustment=k=>delta.reduce((sum,d,l)=>sum+d*weights.reduce((a,[n,w])=>a+w*table.blocks[b][l][n][j][k],0),0)*1e-6
   const old=leg.pathLengths[i]
   leg.pathLengths[i]=old*f+adjustment(0)
   for(const [k,a] of indices.entries()){
    const col=patella.indexOf(name)
    const diff=a===2&&col>=0?(shin-f)*mix(kneeGrid,q[2])
      .reduce((acc,[r,w])=>acc+w*table.patella[r][col],0)*1e-6:adjustment(k+1)
    if(col===0&&a===2)kneeOffset=diff
    leg.arms[i][a]=leg.arms[i][a]*f+diff
   }
   i++
  }
 }
 deepHip(leg,q,s,kneeOffset)
 return {points,ratios:fibers(leg,s)}
}
const degrees=table.elbow.map((_,i)=>5*i)
export function elbowPaths(angle,s){
 const d=[s.shoulder-s.upper,s.lower-s.upper,s.h-s.upper]
 return [0,1,2].map(j=>[0,1].map(k=>mix(degrees,angle).reduce((sum,[n,w])=>
  sum+w*(s.upper*table.elbow[n][j][k]+d.reduce((a,x,i)=>a+x*table.grad[i][n][j][k],0)),0)*1e-6))
}
