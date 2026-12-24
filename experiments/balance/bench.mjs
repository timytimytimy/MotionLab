import bench from '../../src/motions/bench/index.js'
const m=bench.createModel(),rows=[]
for(const left of [40,50,60])for(const kg of [0,100,150])for(let i=0;i<=10;i++){
 const p={...bench.makePreset(bench.initial),effort:{side:'both',muscle:'major',capacity:100,spread:10,left}}
 const f=m.solve(p,i/20,{muscles:false,massKg:kg})
 const {contacts,residual,barResidual}=f.simulation.support
 if(!residual.balanced||!barResidual.balanced)throw Error('unbalanced')
 const joints=Object.fromEntries(Object.entries(f.joints).map(([k,v])=>[k,v.world]))
 rows.push({joints,contacts,bar:f.equipment.bar.centerOfMass,kg})
}
console.log(JSON.stringify(rows))
