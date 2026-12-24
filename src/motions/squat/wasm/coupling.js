// All distances in metres, all forces in N, pressure in kPa, angles in rad.
// Symmetric vertical springs at the same bar station in the sagittal plane.
// The grip can pull. The back cannot carry tension.
export function contact({weight=981,preload=0,backK=120000,handK=500,shelf=0}={}){
 if(![weight,preload,backK,handK,shelf].every(Number.isFinite)||weight<=0||backK<=0||handK<=0)throw RangeError('contact')
 const compression=Math.max(0,(weight-2*(preload+handK*shelf))/(backK+2*handK))
 const back=backK*compression,hand=(weight-back)/2
 const deflection=(hand-preload)/handK
 return {hand,back,deflection,compression,gap:deflection-shelf-compression,
  balance:weight-back-2*hand,closed:back>0}
}
// Linearized volume constraint. Three active boundaries drive signed inward
// displacements. The pressure multiplier supplies the opposing surface forces.
export function cavity({wall,diaphragm,floor,shortening=0}){
 const a=[wall,diaphragm,floor]
 if(!a.every(v=>Number.isFinite(v)&&v>=0&&v<=1)||!Number.isFinite(shortening))throw RangeError('activation')
 const end=Math.PI*.1**2,areas=[2*Math.PI*.1*.3303,end,end]
 const k=[1.6e6,90000,120000],max=[4800,710,635]
 const active=a.map((v,i)=>v*max[i])
 const compliance=areas.reduce((s,A,i)=>s+A*A/k[i],0)
 const displaced=active.reduce((s,F,i)=>s+areas[i]*F/k[i],end*shortening)
 const pa=Math.max(0,displaced/compliance)
 const displacement=active.map((F,i)=>(F-pa*areas[i])/k[i])
 const residual=displacement.reduce((s,x,i)=>s+areas[i]*x,end*shortening)
 return {pressure:pa/1000,active,displacement,residual,stiffness:end**2/compliance,slack:pa===0}
}
const rad=Math.PI/180
const shift=(x,v,t)=>x.map((s,i)=>s+t*v[i])
export function advance(config,initial,dt=.002){
 const {pitch,rack,preload=0,loss=.2,pulse=15}=config
 if(!Number.isFinite(pitch)||!['low','high'].includes(rack)||!(dt>0&&dt<=.005)||Math.abs(.01/dt-Math.round(.01/dt))>1e-8)throw RangeError('integration')
 const a=pitch*rad,h=rack==='low' ? .453 : .521,b=rack==='low'?-.11:-.107
 const pos=(len,dx,t)=>[len*Math.sin(t)+dx*Math.cos(t),len*Math.cos(t)-dx*Math.sin(t)]
 const [x0,y0]=pos(h,b,a),[x1,y1]=pos(h-.29,b,a)
 // Linearized lumbar and thoracic inertia includes the same 100 kg bar.
 const A=4.2+100*(x0*x0+y0*y0),B=100*(x0*x1+y0*y1),D=1.1+100*(x1*x1+y1*y1),det=A*D-B*B
 const ref=cavity(config),start=contact({preload})
 const muscleMoment=initial.drive*initial.gain/initial.perNm
 function derivative(t,state,output=false){
  const [l,r,s,vl,vr,vs]=state
  const release=Math.max(0,Math.min(1,(t-.05)/.05,(.4-t)/.05))*loss
  const hit=pulse*Math.max(0,Math.min(1,(t-.1)/.01,(.2-t)/.01))
  const [xl]=pos(.29,0,a+l),[xt]=pos(h-.29,b,a+l+r)
  const dx=xl+xt-x0+.045*s,upper=xt-x1+.045*s
  const air=cavity({...config,shortening:.04251*l+.012*r})
  const dp=(air.pressure-ref.pressure)*Math.PI*10
  const load=contact({preload,shelf:.045*s})
  // Elastic coupling U = 0.5*28*(s-.8*r)^2. Dissipation and
  // neutral-position torque are common to both paired trials.
  const link=28*(s-.8*r)
  const L=981*dx+release*muscleMoment+hit-1100*l-165*vl-.04251*dp
  const T=981*upper+.55*hit+.32*release*muscleMoment-550*r-64*vr-.012*dp+.8*link
  const S=.045*(load.back-start.back)-link-14*s-2.8*vs
  if(output)return {t,lumbar:l/rad,thoracic:r/rad,scapula:s/rad,barMm:1000*dx,
   hipNm:981*dx/2,pressure:air.pressure,back:load.back,hand:load.hand,
   release,drive:initial.drive*(1-release),contactError:load.balance,volumeError:air.residual}
  return [vl,vr,vs,(D*L-B*T)/det,(A*T-B*L)/det,S/.12]
 }
 const rows=[],stride=Math.round(.01/dt)
 let state=Array(6).fill(0)
 for(let i=0;i<=160*stride;i++){
  const t=i*dt
  if(i%stride===0)rows.push(derivative(t,state,true))
  if(i===160*stride)break
  const k1=derivative(t,state),k2=derivative(t+dt/2,shift(state,k1,dt/2))
  const k3=derivative(t+dt/2,shift(state,k2,dt/2)),k4=derivative(t+dt,shift(state,k3,dt))
  state=state.map((z,j)=>z+dt*(k1[j]+2*k2[j]+2*k3[j]+k4[j])/6)
  if(!state.every(Number.isFinite)||Math.max(...state.slice(0,3).map(Math.abs))>8*rad)throw RangeError('outside small-angle range')
 }
 return rows
}
