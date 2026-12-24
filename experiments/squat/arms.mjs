import {resolve} from 'node:path'
const {default:m}=await import(resolve(process.argv[2],'src/motions/squat/index.js'))
const model=m.createModel(),out={}
for (let key of ['high','low']){
 let p=m.makePreset(key),f=model.solve(p,0,{muscles:false}),a=f.metrics.pitch*Math.PI/180,c=Math.cos(a),s=Math.sin(a)
 let [x,y,z]=f.equipment.bar.position
 out[key]=[...['upper_arm_r','forearm_r','hand_r'].map(n=>f.joints[n].world),[-p.grip/200,y,z]].map(([X,Y,Z])=>[(Z-z)*c-(Y-y)*s,(Y-y)*c+(Z-z)*s,-X])
}
console.log(JSON.stringify(out))
