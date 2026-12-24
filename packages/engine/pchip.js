// Shape-preserving Hermite on an irregular grid. Split on every missing knot.
function endpoint(h0,h1,d0,d1){
  const slope=((2*h0+h1)*d0-h0*d1)/(h0+h1)
  if(Math.sign(slope)!==Math.sign(d0))return 0
  return d0*d1<=0&&Math.abs(slope)>3*Math.abs(d0)?3*d0:slope
}
function fill(points,grid,output){
  if(points.length===0)return
  const n=points.length,width=points[0][1].length
  const px=points.map(p=>p[0]),y=points.map(p=>p[1])
  const h=px.slice(1).map((x,i)=>x-px[i])
  const delta=h.map((step,i)=>y[i].map((v,k)=>(y[i+1][k]-v)/step))
  const slopes=points.map((_,i)=>Array.from({length:width},(_,k)=>{
    if(n===1)return 0
    if(n===2)return delta[0][k]
    if(i===0)return endpoint(h[0],h[1],delta[0][k],delta[1][k])
    if(i===n-1)return endpoint(h[i-1],h[i-2],delta[i-1][k],delta[i-2][k])
    const a=delta[i-1][k],b=delta[i][k]
    if(a*b<=0)return 0
    const l=2*h[i]+h[i-1],r=h[i]+2*h[i-1]
    return (l+r)/(l/a+r/b)
  }))
  grid.forEach((x,index)=>{
    if(x<px[0]||x>px[n-1])return
    const j=px.findIndex(t=>t>=x)
    if(px[j]===x){output[index]=y[j];return}
    const i=j-1,u=(x-px[i])/h[i],v=1-u
    output[index]=y[i].map((a,k)=>a*v*v*(1+2*u)+y[j][k]*u*u*(1+2*v)+
      h[i]*u*v*(v*slopes[i][k]-u*slopes[j][k]))
  })
}
export function curve(points,grid){
  const result=grid.map(()=>null)
  let block=[]
  for(const p of points){
    if(p[1]===null){fill(block,grid,result);block=[]}
    else block.push(p)
  }
  fill(block,grid,result)
  return result
}
