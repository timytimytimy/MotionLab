import {dot,sub,add,unit,norm,cross} from '../../../packages/engine/motor.js'

// Internal load is half the signed difference ALONG the shaft. Do not
// mistake a common lateral acceleration of the bar for a squeezing force.
export function grasp(contacts){
 const [a,b]=['l','r'].map(s=>contacts.find(c=>c.id==='hand-'+s))
 if(!a||!b)return null
 const axis=unit(sub(a.point,b.point))
 if(norm(axis)<.99)throw Error('握杠点重合')
 const axialN=dot(sub(a.forceN,b.forceN),axis)/2
 const verticalN=(a.forceN[1]+b.forceN[1])/2
 return {axis,axialN,verticalN,ratio:verticalN>1e-6?axialN/verticalN:null}
}

export function assignAxial(contacts,value){
 const {axis,axialN}=grasp(contacts)
 return contacts.map(c=>{
  const sign=c.id==='hand-l'?1:c.id==='hand-r'?-1:0
  return sign?{...c,forceN:add(c.forceN,axis,sign*(value-axialN))}:c
 })
}

// Magnitude of the three-dimensional moment of the contact FORCE only.
// A free couple has no lever and segment inertia is a separate load.
export function gripLever(hand,centre){
 const forceN=norm(hand.forceN)
 const momentNm=norm(cross(sub(hand.point,centre),hand.forceN))
 return {forceN,momentNm,armM:forceN>1e-6?momentNm/forceN:null}
}
