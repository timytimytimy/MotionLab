import squat from '../../src/motions/squat/index.js'
import {groups} from '../../src/families/lower-body/recruit.js'
const model=squat.createModel(),rows=[]
for(const key of ['high','low','half','wide','forward','left']){
 const p=squat.makePreset(key)
 for(let i=0;i<=10;i++){
  const t=i/20,{hip,bar,pitch,toe,legs}=model.geometry(p,t)
  const joints=['l','r'].map(s=>['H','K','A'].map(k=>legs[s][k].toArray()))
  rows.push({key,t,hip,bar,pitch,toe,joints})
 }
}
console.log(JSON.stringify({rows,groups}))
