import atlas from './physiology.json' with {type:'json'}
import high from './high.json' with {type:'json'}
import grad from './grad.json' with {type:'json'}
if(high.sha!==atlas.sha256)throw Error('深屈髋路径来源不一致')
function corners(q,grid,axes){
 let weights=[[0,1]]
 for(const axis of axes){
  const g=grid[axis],v=Math.min(g.at(-1),Math.max(g[0],q[axis]))
  const i=Math.max(0,g.findIndex(x=>x>=v)-1),t=(v-g[i])/(g[i+1]-g[i])
  weights=weights.flatMap(([n,w])=>[[n*g.length+i,w*(1-t)],[n*g.length+i+1,w*t]])
 }
 return weights
}
function sample(data,weights,names,width){
 const stride=names.length*width
 const a=new Float64Array(stride)
 for(const [j,w] of weights)if(w)for(let k=0;k<stride;k++)a[k]+=w*data[j*stride+k]
 return a
}
// Native path length and signed moment-arm samples. The original
// 120° model limit is distinct from this experimental geometric domain.
export function deepHip(leg,q,s,kneeOffset){
 if(q[0]<=110)return
 const mix=Math.min(1,(q[0]-110)/10)
 const blend=(a,b)=>a+(b-a)*mix
 if(q[0]<=145)leg.limited=leg.limited.filter(k=>k!==atlas.axes[0])
 if(q[2]>135&&!leg.limited.includes(atlas.axes[2]))leg.limited.push(atlas.axes[2])
 const delta=[s.hip/s.thigh-1,s.shin/s.thigh-1]
 let i=0
 for(const [b,{names,indices}] of atlas.blocks.slice(0,2).entries()){
  const w=indices.length+1
  const ref=sample(high.blocks[b],corners(q,high.grids,indices),names,w)
  const weights=corners(q,grad.grid,indices)
  const slopes=grad.data.map(d=>sample(d[b],weights,names,w))
  for(let j=0;j<names.length;j++,i++){
   const k=j*w
   const diff=t=>slopes[0][t]*delta[0]+slopes[1][t]*delta[1]
   leg.pathLengths[i]=blend(leg.pathLengths[i],(ref[k]+diff(k))*1e-5*s.thigh)
   for(const [a,axis] of indices.entries()){
    if(names[j]==='recfem'&&axis===2){
     // Use the independently resolved patella correction, not the
     // finite difference through a change in wrapping topology.
     leg.arms[i][axis]=blend(leg.arms[i][axis],ref[k+1+a]*1e-6*s.thigh+kneeOffset)
     continue
    }
    const t=k+1+a
    leg.arms[i][axis]=blend(leg.arms[i][axis],(ref[t]+diff(t))*1e-6*s.thigh)
   }
  }
 }
}
