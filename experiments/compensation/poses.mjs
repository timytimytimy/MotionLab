import squat from '../../src/motions/squat/index.js'
import {groups} from '../../src/families/lower-body/recruit.js'
const model=squat.createModel(),rows=[]
for(const rack of ['high','low']){
 const p=squat.makePreset(rack)
 for(let ds=-8;ds<=8;ds+=2)for(let db=-2;db<=2;db++){
  const shin=p.shin+ds,balance=p.balance+db
  if(shin<24||shin>44)continue
  const {hip,bar,pitch,toe,legs}=model.geometry({...p,shin,balance},.5)
  const joints=['l','r'].map(s=>['H','K','A'].map(k=>legs[s][k].toArray()))
  const m=model.measure({...p,shin,balance},.5)
  rows.push({rack,shin,balance,ds,db,hip,bar,pitch,toe,joints,
   frame:{pitch:m.pitch,hip:m.l.hipAngle,knee:m.l.kneeAngle,x:bar.z-hip.z,y:bar.y-hip.y}})
 }
}
console.log(JSON.stringify({groups,rows}))
