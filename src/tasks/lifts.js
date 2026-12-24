// Prescribed V61 trials. These describe the inputs, not predicted trajectories.
export const bench=Object.freeze({
 supine:true,headPad:true,pressure:6,
 clock:t=>t>.5?t+.055*Math.sin(4*Math.PI*t)-.008*(1-Math.cos(4*Math.PI*t)):t,
 candidate:{key:'touch',label:'触胸点',step:2,min:9,max:23,unit:' cm'}
})
export const squat=Object.freeze({
 backContact:true,pressureCoupling:true,
 clock:t=>(t<.5 ? .92*t : 1-.92*(1-t))-.06*Math.sin(2*Math.PI*t),
 candidate:{key:'shin',label:'小腿前倾',step:3,min:24,max:44,unit:'°'}
})
export const pull=Object.freeze({
 gripLimit:550,
 trial:(o,event)=>({column:true,collapse:true,loss:event?o.loss??65:0}),
 candidate:{key:'hip',label:'起拉髋高',step:2,min:49,max:64,unit:' cm'}
})

// Compatibility lookup for recorded trials. New callers can supply a descriptor.
const presets=new Map([['bench',bench],['squat',squat],['deadlift',pull],['sumo-deadlift',pull]])
export const taskFor=id=>typeof id==='object'&&id?id:presets.get(id)??{}
