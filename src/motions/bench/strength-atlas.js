import atlas from './strength.json' with {type:'json'}

// Each grid point stores its minimum common strength and one or more
// independently checked force distributions, in descending order of capacity.
export function readAtlas(onRow){
  const raw=Uint8Array.from(atob(atlas.data),ch=>ch.charCodeAt(0))
  const view=new DataView(raw.buffer)
  let pos=0
  const lookup=new Map()
  function num(){
    const f=view.getFloat32(pos,true)
    pos+=4
    return f
  }
  for(let i=0;i<atlas.count;i++){
    const key=raw.subarray(pos,pos+10).join(',')
    pos+=10
    const need=num(),lower=num(),count=raw[pos++],options=[]
    for(let j=0;j<count;j++){
      const scale=raw[pos++]/atlas.scaleUnits,peak=num(),row=new Float32Array(35)
      row[33]=lower
      row[34]=num()
      const start=pos
      pos+=5
      for(let k=0;k<33;k++)if(raw[start+(k>>3)]&(1<<(k%8)))row[k]=num()
      options.push({scale,peak,row})
      onRow(row)
    }
    lookup.set(key,{need,options})
  }
  if(pos!==raw.length||lookup.size!==atlas.count)throw Error('力量数据不完整')
  return lookup
}

export function solutionAt(record,strength){
  if(!record||record.need>strength)return null
  let solution
  for(const item of record.options){
    if(item.scale<strength)break
    solution=item
  }
  if(!solution||solution.peak>strength+1e-5)return null
  return solution
}
