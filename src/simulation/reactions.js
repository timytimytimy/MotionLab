// Loads act on the same free body and use world SI coordinates.
export function equilibrium(loads){
 const forceN=[0,0,0],momentNm=[0,0,0]
 for(const {point,forceN:f,coupleNm=[0,0,0]} of loads){
  for(let i=0;i<3;i++){
   const j=(i+1)%3,k=(i+2)%3
   forceN[i]+=f[i]
   momentNm[i]+=point[j]*f[k]-point[k]*f[j]+coupleNm[i]
  }
 }
 const errorN=Math.hypot(...forceN),errorNm=Math.hypot(...momentNm)
 return {forceN,momentNm,errorN,errorNm,balanced:errorN<1e-6&&errorNm<1e-6}
}

// Nonnegative vertical reactions on prescribed contact patches. Minimize
// sum(F^2 / weight) subject to force, pitch and roll equilibrium. Search
// smaller active sets only when the unconstrained solution is inadmissible.
export function verticalSupports(loads,sites){
 const r=equilibrium(loads)
 const target=[-r.forceN[1],-r.momentNm[2],r.momentNm[0]]
 if(sites.length>10||sites.some(s=>!(s.weight>0)))throw RangeError('支撑点参数无效')
 let best=null,cost=Infinity
 const seen=new Set()
 function visit(mask){
  if(seen.has(mask))return
  seen.add(mask)
  const rows=sites.map(({point:[x,,z]},i)=>mask&(1<<i)?[1,x,z]:[0,0,0])
  const a=target.map((v,i)=>[...target.map((_,j)=>rows.reduce((s,b,k)=>s+b[i]*b[j]*sites[k].weight,0)),v])
  // Rank-deficient supports (a line or a point) can still carry a centred load.
  const pivots=[]
  for(let i=0;i<3;i++){
   if(Math.abs(a[i][i])<1e-12)continue
   const d=a[i][i]
   a[i]=a[i].map(v=>v/d)
   for(let j=0;j<3;j++)if(i!==j){
    const factor=a[j][i]
    a[j]=a[j].map((v,k)=>v-factor*a[i][k])
   }
   pivots.push(i)
  }
  const f=rows.map((b,i)=>sites[i].weight*pivots.reduce((s,j)=>s+b[j]*a[j][3],0))
  if(f.some(v=>v< -1e-7)){
   for(let i=0;i<f.length;i++)if(f[i]<-1e-7)visit(mask&~(1<<i))
   return
  }
  const score=f.reduce((s,v,i)=>s+v*v/sites[i].weight,0)
  if(score>=cost)return
  const contacts=sites.map(({id,point},i)=>({id,point,forceN:[0,Math.max(0,f[i]),0]}))
  const residual=equilibrium([...loads,...contacts])
  if(residual.balanced){best={contacts,residual};cost=score}
 }
 visit((1<<sites.length)-1)
 return best??{contacts:[],residual:r,error:'无可行竖向支撑'}
}

export function gravityLoads(body,bar){
 return [...body.map(([kg,p],i)=>({id:'mass-'+i,point:p.toArray(),forceN:[0,-kg*9.81,0]})),
  {id:'bar',point:bar.centerOfMass??bar.position,forceN:[0,-bar.massKg*9.81,0]}]
}
export function stanceReport(frame,chains,p,options){
 const {body,plateN,friction}=frame.contact,bar=frame.equipment.bar
 const contacts=['l','r'].map(s=>{
  const {point,forceN}=frame.support[s].contacts[0]
  return {id:'foot-'+s,point,forceN,marginN:friction*forceN[1]-Math.hypot(forceN[0],forceN[2])}
 })
 if(plateN>0)contacts.push({id:'plates',point:[bar.position[0],0,bar.position[2]],forceN:[0,plateN,0]})
 const {l,r}=frame.simulation.recruitment
 const load=l?.link?.load
 const hand=l?.pull?.hand??load?.hand??(l?.hasArm||options.motor&&frame.motionId==="squat"?(options.hand??0):undefined)
 const report={contacts,residual:equilibrium([...gravityLoads(body,bar),...contacts])}
 if(Number.isFinite(hand)&&Number.isFinite(p.grip)){
  const [x,y,z]=bar.position
  const hands=['l','r'].map((s,i)=>({id:'hand-'+s,point:[x+(i?-1:1)*p.grip/200,y,z],
   forceN:[0,i?(r?.pull?.hand??hand):hand,0]}))
  Object.assign(report,barSupport(bar,hands,load?.back??(l?.pull?0:bar.massKg*9.81-2*hand),plateN))
 }
 return report
}

// Keep internal equipment exchanges separate from the system free body.
// Equal and opposite forces cancel in the combined human + equipment solve.
export function barSupport(bar,hands,backN=0,plateN=0){
 const applied=hands.map(({id,point,forceN})=>({id,point,forceN}))
 if(backN)applied.push({id:'back',point:bar.position,forceN:[0,backN,0]})
 const loads=[...applied,...gravityLoads([],bar)]
 if(plateN)loads.push({point:bar.position,forceN:[0,plateN,0]})
 return {onBar:applied,barResidual:equilibrium(loads)}
}
