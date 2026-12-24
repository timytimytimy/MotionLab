import {readFileSync} from 'node:fs'
import {strict as assert} from 'node:assert'
import {section,pathAt,span,inertialPart} from '../../packages/engine/index.js'
import {properties,bundles} from '../../src/biomechanics/human/leg/index.js'
const {curves}=JSON.parse(readFileSync(process.argv[2]))
const rad=Math.PI/180
for(const {key,names,data} of curves){
 const rejected=[],errors=[]
 for(const [j,name] of names.entries()){
  const k=1+2*j
  const samples=data.filter((_,i)=>!(i%2)).map(r=>[r[0]*rad,r[k],r[k+1]])
  for(const [i,row] of data.entries()){
   const q=row[0]*rad,{length,arm}=section(samples,q)
   let atlas=0,pathError=0
   if(/^(knee|hip)/.test(key)){
    const knee=key.startsWith('knee')
    const leg=properties([knee?110:row[0],-20,knee?row[0]:120,0],true)
    const idx=bundles.indexOf(name.slice(0,-2))
    atlas=Math.abs(leg.arms[idx][knee?2:0]-row[k+1])
    pathError=Math.abs(leg.pathLengths[idx]-row[k])
    const mirror=curves.find(x=>x.key===key.slice(0,-1)+(key.endsWith('r')?'l':'r')).data[i]
    if(Math.abs(mirror[k]-row[k])>.0001||Math.abs(mirror[k+1]-row[k+1])>.0002)rejected.push(name+' mirror '+row[0])
   }
   const e=[Math.abs(length-row[k]),Math.abs(arm-row[k+1]),atlas,pathError].map(x=>1000*x)
   if(e[0]>.25||e[1]>1||e[2]>1||e[3]>.25)rejected.push(name+' '+row[0])
   errors.push(e)
   if(i%2){
    const f=x=>section(samples,x).length
    assert.ok(Math.abs((f(q+1e-6)-f(q-1e-6))/2e-6+arm)<1e-7)
   }
  }
 }
 if(key==='cuff')assert.deepEqual(rejected,Array.from({length:10},(_,i)=>'Subscapularis_M '+(-46+i*4)))
 else assert.deepEqual(rejected,[])
 console.log(key,errors.length,[0,1,2,3].map(j=>Math.max(...errors.map(e=>e[j])).toFixed(4)),rejected.length,rejected.slice(0,8))
}
// Independent two-hinge example, SI. Virtual work from the endpoint
// wrench and the geometric length difference must agree on both hinges.
for(const side of [-1,1])for(const axis of [undefined,[0,0,1]]){
 const pose=([a,b])=>({points:[[-.2,.03*side,0],[.1*Math.cos(a)+.11*Math.cos(a+b),side*(.1*Math.sin(a)+.11*Math.sin(a+b)),axis ? .01 : 0]],
 wraps:[{axis,radius:.06,center:[0,0,0]}]})
 const q=[.2,-.25],{arms,pieces}=pathAt(pose,q)
 const end=pose(q).points[1],p=pieces[0]
 assert.ok(p.arc>0)
 for(const [i,o] of [[0,[0,0]],[1,[.1*Math.cos(q[0]),side*.1*Math.sin(q[0])]]]){
  const moment=side*((end[0]-o[0])*p.pull[1]-(end[1]-o[1])*p.pull[0])
  assert.ok(Math.abs(moment-arms[i])<1e-8)
 }
}
assert.throws(()=>span([0,0,0],[1,0,0],{center:[0,0,0],radius:.1}))
assert.deepEqual(inertialPart('link',2,[0,0,0],[0,0,0,1],[1,2,3]).I,[2,8,18])
