// Pack only validated solutions. Run with a fresh directory from joint_grid.py.
// Each strength stores a bit mask and nonzero tensions in hundredths of N.
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import assert from 'node:assert/strict'
import {combinations,dimensions,phases,retractions,gridVersion} from '../../src/motions/bench/grid-spec.js'
import {regions,total} from '../../src/motions/bench/regions.js'
import {decodeBlock} from '../../src/motions/bench/joint-format.js'
import {solutionAt} from '../../src/motions/bench/strength-atlas.js'
import {capacities} from '../../src/motions/bench/capacity.js'

const [folder,out,oneGrip]=process.argv.slice(2)
mkdirSync(out,{recursive:true})
const stage={regions:regions.map(()=>0),extension:0}
let solutions=0,gaps=0,fitted=0,eligible=0,largestError=0
function pack(data){
  const input=new Map(data.rows.map(([t,r,...row])=>[t+','+r,row]))
  assert.equal(input.size,data.rows.length)
  assert.deepEqual(data.errors,[])
  const bin=Buffer.alloc(256*1024)
  let pos=0
  const entries=[]
  for(const t of phases)for(const r of retractions){
    const item=input.get(t+','+r)
    entries.push(item)
    if(!item){
      pos=bin.writeFloatLE(-1,pos)
      gaps++
      continue
    }
    const [lower,need,options]=item
    assert.ok(lower>=0 && lower<=60 && Number.isFinite(need) && need>=0)
    pos=bin.writeFloatLE(need,pos)
    pos=bin.writeUInt16LE(Math.round(100*lower),pos)
    pos=bin.writeUInt8(options.length,pos)
    let previous=6
    for(const [scale,peak,elbow,...values] of options){
      assert.ok(need<=scale && scale<previous && peak>=0 && peak<=scale+1e-6)
      assert.ok(Number.isFinite(elbow) && values.length===33 && values.every(x=>Number.isFinite(x)&&x>=0))
      previous=scale
      pos=bin.writeUInt8(scale*4,pos)
      pos=bin.writeUInt16LE(Math.round(peak*1e4),pos)
      pos=bin.writeInt16LE(Math.round(elbow*100),pos)
      const mask=pos
      pos+=5
      for(const [k,value] of values.entries()){
        const n=Math.round(value*100)
        if(!n)continue
        bin[mask+(k>>3)]|=1<<(k%8)
        pos=bin.writeUInt16LE(Math.min(n,65535),pos)
        if(n>=65535)pos=bin.writeUInt32LE(n,pos)
      }
    }
  }
  // Round-trip every column, including strength selection at the boundary.
  const encoded=bin.subarray(0,pos).toString('base64')
  const decoded=decodeBlock(encoded)
  let inGrid=0
  for(const [i,entry] of entries.entries()){
    const record=decoded[i]
    if(!entry){assert.equal(record,null);continue}
    inGrid++
    const [lower,need,options]=entry
    for(const scale of capacities)
      assert.equal(!!solutionAt(record,scale),need<=scale)
    if(need<=2.5)eligible++
    assert.equal(record.options.length,options.length)
    for(const [j,{row,peak,scale}] of record.options.entries()){
      const [s,p,e,...values]=options[j]
      assert.ok(s===scale && Math.abs(p-peak)<=.000051)
      for(const [k,x] of [...values,lower,e].entries())
        largestError=Math.max(largestError,Math.abs(row[k]-x))
      assert.ok(largestError<=.0051)
      stage.extension=Math.max(stage.extension,-row[34])
      regions.forEach(([,ids],k)=>stage.regions[k]=Math.max(stage.regions[k],total(row,ids)))
      solutions++
    }
  }
  assert.equal(inGrid,input.size)
  fitted+=inGrid
  return encoded
}
const files=[]
for(const [grip,flare] of combinations(dimensions.slice(0,2))){
  if(oneGrip && grip!==Number(oneGrip))continue
  const block={}
  for(const tail of combinations(dimensions.slice(2))){
    const id=[grip,flare,...tail].join('_')
    block[id]=pack(JSON.parse(readFileSync(join(folder,id+'.json'),'utf8')))
  }
  const file='g'+grip+'-'+flare+'.atlas.json'
  writeFileSync(join(out,file),JSON.stringify(block)+'\n')
  files.push(file)
}
if(!oneGrip){
  const imports=files.map((file,i)=>"import b"+i+" from './"+file+"' with {type:'json'}")
  const catalog=[...imports,'export const version='+gridVersion,
    'export const groups={'+files.map((file,i)=>JSON.stringify(file.split('.')[0].slice(1).replace('-','_'))+':b'+i).join(',')+'}',
    'export const jointPeaks='+JSON.stringify(stage)]
  writeFileSync(join(out,'catalog.js'),catalog.join('\n')+'\n')
}
console.log({fitted,gaps,eligible,solutions,largestError})
