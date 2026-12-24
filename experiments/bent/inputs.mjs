import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
const rows=[]
for(const m of [conv,sumo]){
 const b=m.createModel(),p=m.makePreset('standard'),g=b.geometry(p,.04)
 const {shoulder,palm,arm}=b.dimensions
 rows.push({id:m.id,hip:g.hip.toArray(),bar:g.bar.toArray(),shoulder:shoulder.toArray(),palm:palm.toArray(),arm,grip:p.grip})
}
console.log(JSON.stringify(rows))
