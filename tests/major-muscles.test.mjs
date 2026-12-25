import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,existsSync,readdirSync} from 'node:fs'
import {muscleSections} from '../src/core/muscle-groups.js'
import {library} from '../src/easy/scenarios.js'

const dir='dist/client'
const files=existsSync(dir)?readdirSync(dir):[]
for(const id of Object.keys(library)){
 const m=(await import('../src/motions/'+id+'/index.js')).default
 test(id+' declares its own major muscles',()=>{
  assert.ok(m.majorMuscles.length>=6)
  assert.equal(new Set(m.majorMuscles).size,m.majorMuscles.length)
 })
 const name=files.find(file=>file.startsWith('easy-'+id+'-'))
 if(name)test(id+' groups every bilateral row once and retains the major set for every scenario',()=>{
  const data=JSON.parse(readFileSync(dir+'/'+name))
  for(const {groups} of Object.values(data)){
   const sections=muscleSections(m,groups)
   const indices=sections.flatMap(s=>[...s.major,...s.other])
   assert.deepEqual(indices.sort((a,b)=>a-b),groups.map((_,i)=>i))
   const selected=sections.flatMap(s=>s.major)
   assert.equal(selected.length,m.majorMuscles.length)
   for(const k of m.majorMuscles)assert.ok(selected.some(i=>groups[i][1].includes(k)),k)
   assert.ok(!sections.some(s=>s.id==='other'))
   const first=sections.findIndex(s=>!s.major.length)
   if(first>=0)assert.ok(sections.slice(first).every(s=>!s.major.length))
   if(id==='squat')assert.deepEqual(sections.slice(0,3).map(s=>s.id),['hips','thigh','trunk'])
  }
 })
}
test('a new mesh or an unmapped muscle stays available and the solver order is untouched',()=>{
 const rows=[['new',[]],['B',['extra','soleus']],['A',['gluteus_maximus']]]
 const result=muscleSections({majorMuscles:['gluteus_maximus','soleus']},rows)
 assert.deepEqual(result.map(s=>[s.id,s.major,s.other]),[['hips',[2],[]],['calf',[1],[]],['other',[],[0]]])
 assert.equal(rows[0][0],'new')
})
