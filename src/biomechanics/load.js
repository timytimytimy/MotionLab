// Geometry in metres, total load in kg. Keep signs in the motion-specific model.
export const verticalMomentArm=(joint,point)=>Math.hypot(joint.x-point.x,joint.z-point.z)
export const verticalForce=(kg,contacts=1)=>kg*9.81/contacts
export function externalMoments(joints,points,contact,force){
  return Object.fromEntries(joints.map(k=>[k,force*verticalMomentArm(points[k],contact)]))
}

// Keys and sides are supplied by the package. Sample at both endpoints.
export function samplePeaks({geometry,params,measure,keys,sides,steps=400}){
  const result=Object.fromEntries(sides.map(s=>[s,Object.fromEntries(
    keys.map(k=>[k,{values:[],peak:0,time:0}]))]))
  for(let i=0;i<=steps;i++){
    const t=i/steps,frame=geometry(params,t)
    for(const s of sides){
      const row=measure(frame[s],s)
      for(const k of keys){
        const item=result[s][k],value=row[k]
        item.values.push(value)
        if(value>item.peak+1e-12){item.peak=value;item.time=t}
      }
    }
  }
  return result
}
