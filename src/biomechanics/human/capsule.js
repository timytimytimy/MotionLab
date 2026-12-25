// Centred, transverse reaction model. Forces pass through the head centre.
// The ellipse is the geometric outer envelope, not a dislocation threshold.
// Lippitt et al., table II. Translation is opposite the restoring reaction.
const travelMM=1.7
export function capsuleTension(mm,size){
 const e=Math.max(0,mm/(35.5*size))
 // SGHL nominal law (Dalman & Saul), passive equivalent along the load
 // direction. Do not sum several bands as if they were parallel.
 return 600*size**2*(e<=.06?e*e/.12:e-.03)
}
export function capsuleReserve(g){
 const size=g.size
 return capsuleTension(travelMM*size,size)/Math.max(...g.slopes)
}
export function resolveCapsule(g,axial,ap,superior){
 const N=Math.max(0,axial),s=g.size
 const shear=Math.hypot(ap,superior),rim=Math.hypot(ap/g.slopes[0],superior/g.slopes[1])
 const slope=rim?shear/rim:Math.min(...g.slopes)
 const intact=Math.hypot(ap/(ap<0?.35:.33),superior/(superior>=0?.64:.59))
 const excised=Math.hypot(ap/(ap<0?.28:.25),superior/(superior>=0?.41:.47))
 const lip=excised?1-intact/excised:0
 // Progressive labral engagement partitions, never widens, the original
 // geometric support. Invert monotone shear vs equivalent displacement.
 const bed=N*slope*(1-lip),edge=N*slope*lip,travel=travelMM*s
 const cap=capsuleTension(travel,s)
 const out=Math.max(0,shear-N*slope-cap)
 let a=0,b=1
 if(!out&&shear)for(let i=0;i<36;i++){
  const t=(a+b)/2
  if(bed*t+edge*t*t+capsuleTension(t*travel,s)<shear)a=t
  else b=t
 }
 const u=shear?b:0,translationMM=u*travel
 const capsuleN=capsuleTension(translationMM,s)
 return {bedN:bed*u,labrumN:edge*u*u,capsuleN,translationMM,unbalancedShearN:out,
  geometricGapN:Math.max(0,rim-axial),deficitN:Math.max(0,-axial,out/slope),
  // Separate low-load experimental comparator, never extrapolated as a
  // hard safety limit for a loaded lift.
  referenceRatio:N?intact/N:null}
}
