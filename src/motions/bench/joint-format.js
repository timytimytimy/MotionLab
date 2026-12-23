import {phases,retractions} from './grid-spec.js'

// A block is one set of five slider coordinates. Within a block each phase
// holds seven retractions. Zero options with a finite need means that even
// the highest strength was insufficient. A negative need marks an IK gap.
export function decodeBlock(data){
  const bin=atob(data),bytes=new Uint8Array(bin.length)
  for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i)
  const view=new DataView(bytes.buffer)
  let pos=0
  function word(){
    const v=view.getUint16(pos,true)
    pos+=2
    return v
  }
  function force(){
    const v=word()
    if(v!==65535)return v/100
    const n=view.getUint32(pos,true)
    pos+=4
    return n/100
  }
  const rows=[]
  for(let i=0;i<phases.length*retractions.length;i++){
    const need=view.getFloat32(pos,true)
    pos+=4
    if(need<0){rows.push(null);continue}
    const lower=word()/100, count=view.getUint8(pos++), options=[]
    for(let j=0;j<count;j++){
      const scale=view.getUint8(pos++)/4,peak=word()/10000
      const row=new Float64Array(35)
      row[33]=lower
      row[34]=view.getInt16(pos,true)/100
      pos+=2
      const mask=pos
      pos+=5
      for(let k=0;k<33;k++)if(bytes[mask+(k>>3)]&(1<<(k%8)))row[k]=force()
      options.push({scale,peak,row})
    }
    rows.push({need,options})
  }
  if(pos!==bytes.length)throw Error('卧推张力块长度错误')
  return rows
}
