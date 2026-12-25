// SI. Sagittal x anterior, y upward, positive external flexion.
// A cut sees all masses above it. Apply d'Alembert forces at their
// actual COMs, not one angular acceleration copied down the column.
export function inertialWrench(origin,particles,dt){
 let moment=0,down=0,back=0
 for(const {m,prev,now,next} of particles){
  const [x,y]=now
  const dx=m*((next[0]-x)+(prev[0]-x))/(dt*dt)
  const dy=m*((next[1]-y)+(prev[1]-y))/(dt*dt)
  moment+=(x-origin[0])*dy-(y-origin[1])*dx
  down+=dy
  back+=dx
 }
 return {moment,down,back}
}

// Equivalent rib supports. Rigid girdle on parallel elastic patches.
// Solve common translation and pitch by complementary energy, carrying
// both vertical load and the free shoulder couple. Signed reactions
// include tension from the suspensory tissues. No additional bar load.
export function girdle(cuts,shoulder,load,moment,spread=.105){
 const ribs=cuts.slice(5)
 let a=0,b=0,d=0
 const contacts=ribs.map(([x,y])=>{
  const u=x-shoulder[0],v=y-shoulder[1]
  const k=Math.exp(-.5*(v/spread)**2)
  // Rotational compliance represents a patch with a finite AP lever.
  const h=u*u+.085**2
  a+=k;b+=k*u;d+=k*h
  return {u,k,h}
 })
 const det=a*d-b*b,shift=(load*d-b*moment)/det,tilt=(a*moment-load*b)/det
 let force=0,couple=0,share=0
 const rows=[]
 for(let i=16;i>=0;i--){
  if(i>=5){
   const {u,k,h}=contacts[i-5]
   force+=k*(shift+u*tilt)
   couple+=k*(u*shift+h*tilt)
   share+=k/a
  }
  rows[i]={force,couple,share}
 }
 return rows
}

// Composite cross-section: constant nucleus pressure and nonlinear
// annulus in axial strain, plus tension-only axial fiber projections.
// Solve the two resultants with Newton iterations on strain and curvature.
// Full-compression kern for the elliptical section. The nucleus has
// uniform pressure and the annulus carries the bending gradient.
export function discCore(j,size=1){
 const b=(17-7*j/16)*size/1000,ratio=.6
 return b*(1-ratio**4)*35/(4*(60*ratio**2+35*(1-ratio**2)))
}

export function discSection(j,N,M,flex=0,size=1){
 if(!(Number.isFinite(size)&&size>0))throw RangeError("disc scale")
 const a=(24-10*j/16)*size,b=(17-7*j/16)*size,A=Math.PI*a*b
 const slices=32,core=.6,parts=[]
 // Equal area radial midpoint quadrature of the annulus.
 for(let i=0;i<slices;i++){
  const x=Math.sqrt(core**2+(1-core**2)*((i%4)+.5)/4)*Math.cos(2*Math.PI*Math.floor(i/4)/8)
  parts.push(x)
 }
 const w=(1-core**2)/slices
 let e=N/A/50,c=0,front,rear,nucleus,err,peakTension
 for(let it=0;it<32;it++){
  nucleus=60*Math.max(0,e)
  let f=core**2*nucleus,t=0,k=e>0?60*core**2:0,h=0,d=0
  front=rear=f;peakTension=0
  for(const x of parts){
   const z=e+c*x
   const stress=35*z+240*z**3,mod=35+720*z*z
   const fiber=80*Math.max(0,-z)**2
   const s=stress-fiber,q=mod+160*Math.max(0,-z)
   f+=w*s;t+=w*x*s;k+=w*q;h+=w*q*x;d+=w*q*x*x
   if(x<0)peakTension=Math.max(peakTension,fiber)
   if(Math.abs(x)<1e-8){front+=w*s;rear+=w*s}
   else if(x>0)front+=2*w*s
   else rear+=2*w*s
  }
  const r=N/A-f,s=M*1000/(b*A)-t
  err=Math.max(Math.abs(r)*A,Math.abs(s)*A*b/1000)
  if(err<1e-7)break
  const det=k*d-h*h
  e+=(r*d-s*h)/det;c+=(s*k-r*h)/det
 }
 if(!(err<1e-6))throw Error('椎间盘截面未收敛')
 // Distinct fiber direction. Kinematic extension proxy, not axial traction.
 const stretch=Math.max(0,flex*b/((10-4*j/16)*size))
 // The signed resultant M/N includes axial tension. A pressure centre
 // uses only compressive tractions. Integrate the converged field without
 // changing recruitment or the section solution. The centre of the
 // uniform nucleus has zero first moment.
 const netMM=N>0?1000*M/N:null
 const mixed=e<Math.abs(c)
 let pressureMM=netMM
 if(mixed&&N>0){
  let total=core**2*nucleus,moment=0
  const nr=12,nt=48,weight=(1-core**2)/(nr*nt)
  for(let i=0;i<nr;i++){
   const radius=Math.sqrt(core**2+(1-core**2)*(i+.5)/nr)
   for(let j=0;j<nt;j++){
    const x=radius*Math.cos(2*Math.PI*j/nt)
    const z=Math.max(0,e+c*x)
    const load=weight*(35*z+240*z**3)
    total+=load
    moment+=x*b*load
   }
  }
  pressureMM=total>0?moment/total:null
 }
 const centre={netMM,pressureMM,mixed}
 return {area:A,mean:N/A,front,rear,nucleus,peakTension,posteriorStretch:stretch,error:err,centre}
}

// Minimum complementary energy with in-plane translation and pitch.
// Resolve distances along the thorax. All couples use the shoulder origin.
export function materialGirdle(cuts,[x,y],down,back,moment,size){
 const dz=cuts[16][0]-cuts[5][0],dy=cuts[16][1]-cuts[5][1]
 const length=Math.hypot(dz,dy),r2=(.085*size)**2
 let total=0,U=0,V=0
 const ribs=cuts.slice(5).map(([z,h])=>{
  const u=z-x,v=h-y,d=(u*dz+v*dy)/length
  const w=Math.exp(-.5*(d/(.105*size))**2)
  total+=w;U+=w*u;V+=w*v
  return {u,v,w}
 })
 U/=total;V/=total
 const inertia=ribs.reduce((s,{w,u,v})=>s+w*((u-U)**2+(v-V)**2+r2),0)/total
 const gamma=(moment-U*down+V*back)/inertia
 const rows=[]
 let force=0,shear=0,couple=0
 for(let i=16;i>=5;i--){
  const {w,u,v}=ribs[i-5]
  const fy=w/total*(down+gamma*(u-U)),fz=w/total*(back-gamma*(v-V))
  force+=fy;shear+=fz;couple+=u*fy-v*fz+w/total*gamma*r2
  rows[i]={force,shear,couple}
 }
 for(let i=0;i<5;i++)rows[i]={force:down,shear:back,couple:moment}
 return rows
}

// Mannen et al. Tables 1–2, flexion-extension under 400 N follower load.
// [region, count, neutral zone (deg), neutral/elastic stiffness (Nm/deg)].
// Use the adjacent lower group at the thoracolumbar transition.
const bands=[['lower',4,3.09,1.79,2.97],['middle',4,1.13,3.27,4.74],['upper',3,2.01,1.05,2.29]]
export function ribCompliance(i,T){
 const [region,n,width,nz,ez]=bands[i<10?0:i<14?1:2]
 const angle=n*Math.abs(T)/12
 const secant=angle>0?ez+(nz-ez)*Math.min(1,width/(2*angle)):nz
 // n equal torsional springs in series. A common effective lever cancels
 // in the normalized transfer weights. This is not absolute axial stiffness.
 return {region,stiffness:n*secant}
}
// Minimum complementary energy, no free patch couples.
export function ribBridge(cuts,[x,y],down,back,moment,T=0){
 const ribs=cuts.slice(5).map(([z,h],j)=>[z-x,h-y,ribCompliance(j+5,T)])
 const W=ribs.reduce((t,p)=>t+p[2].stiffness,0)
 const mean=k=>ribs.reduce((t,p)=>t+p[k]*p[2].stiffness,0)/W
 const u=mean(0),v=mean(1)
 const I=ribs.reduce((t,[a,b,r])=>t+r.stiffness*((a-u)**2+(b-v)**2),0)
 if(!(I>1e-12))throw RangeError('degenerate thoracic geometry')
 const rot=(moment-u*down+v*back)/I
 let force=0,shear=0,couple=0
 const rows=[]
 for(let i=cuts.length-1;i>=5;i--){
  const [a,b,r]=ribs[i-5],fy=r.stiffness*(down/W+rot*(a-u)),fz=r.stiffness*(back/W-rot*(b-v))
  force+=fy;shear+=fz;couple+=a*fy-b*fz
  rows[i]={force,shear,couple,local:{down:fy,back:fz,z:a,y:b,...r}}
 }
 for(let i=0;i<5;i++)rows[i]={force:down,shear:back,couple:moment}
 return rows
}
