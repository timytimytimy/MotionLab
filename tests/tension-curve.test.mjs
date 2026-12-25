import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,existsSync,readdirSync} from 'node:fs'
import {indexAt,read,pairedSeries,trialSeries} from '../src/presentation/tension-series.js'
import {chartPaths} from '../src/presentation/chart.js'
import {postureRegions} from '../src/core/muscle-groups.js'
import {library} from '../src/easy/scenarios.js'

test('normalized time retains both grids, both sides and the exact crossing',()=>{
 const current={seconds:2,times:[0,.25,2],values:[[1,0,8],[1,4,6],[1,0,0]]}
 const ref={seconds:4,values:[[1,2,2],[1,2,2],[1,2,2]]}
 const {positions,live,base}=pairedSeries(current,ref,0)
 assert.deepEqual(positions,[0,.125,.5,1])
 assert.deepEqual(base,[2,2,2,2])
 assert.equal(live[1],4)
 assert.equal(pairedSeries(current,ref,1).live[1],6)
 const paths=chartPaths(live,base,false,positions)
 assert.match(paths.live,/L125 /)
 assert.match(paths.areas.join(''),/L62.5 /)
 assert.ok(!paths.areas.join('').includes('NaN'))
})
test('short custom trial with an offset, a missing frame and true zeroes',()=>{
 const g=sum=>({names:[{label:'A',meshes:['a'],sum}]})
 const f=(seconds,sum)=>({seconds,simulation:{motor:sum==null?null:{l:g(sum),r:g(sum+1),spine:g(0)}}})
 const row=trialSeries([f(8,1),f(8.25,null),f(9,0),f(10,3)])
 const {positions,live,base}=pairedSeries(row,undefined,0)
 assert.deepEqual(positions,[0,.125,.5,1])
 assert.deepEqual(live,[1,null,0,3])
 assert.deepEqual(base,[null,null,null,null])
 assert.equal(read(row,2,indexAt(row,.5)),1)
 assert.equal(read(row,0,indexAt(row,.35)),null)
 assert.equal(chartPaths(live,base,false,positions).live.match(/M/g).length,2)
})
test('legacy rows are grouped with stable keys and major muscles first',()=>{
 const rows=['pectoralis_minor','trapezius_lower','pectoralis_major_clavicular'].map((k,id)=>({id,label:k,meshes:[k]}))
 const s=postureRegions({majorMuscles:['pectoralis_major_clavicular','trapezius']},rows)
 assert.deepEqual(s.map(g=>[g.label,g.keys,g.preview]),[['胸部',[2,0],1],['背部与肩胛',[1],1]])
})
const dir='dist/client'
for(const id of Object.keys(library)){
 const file=existsSync(dir)&&readdirSync(dir).find(n=>n.startsWith('easy-'+id+'-'))
 if(file)test(id+' all scenario curves preserve original samples for every muscle and side',()=>{
  const data=JSON.parse(readFileSync(dir+'/'+file))
  for(const row of Object.values(data)){
   assert.deepEqual(row.groups,data.base.groups)
   for(let j=0;j<row.groups.length*(id==='elbow-demo'?1:2);j++){
    const {positions,live,base}=pairedSeries(row,data.base,j)
    for(const [r,line] of [[row,live],[data.base,base]]){
     r.values.forEach((v,i)=>{
      const t=r.times?r.times[i]/r.seconds:i/(r.values.length-1)
      assert.equal(line[positions.indexOf(t)],v?.[j+1]??null)
     })
    }
   }
  }
 })
}
