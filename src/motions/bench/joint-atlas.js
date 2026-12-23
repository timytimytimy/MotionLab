import {groups,jointPeaks,version} from './grid/catalog.js'
import {phases,retractions,gridVersion} from './grid-spec.js'
import {decodeBlock} from './joint-format.js'

import {gridSource} from './grid-source.js'
export const jointData=gridSource(groups)
export {jointPeaks}
if(version!==gridVersion)throw Error('卧推张力表版本不匹配')

// A live pose and its reference touch at most 2 × 2^5 blocks. Keep just
// those working sets decoded, independent of how far a user moves a slider.
const recent=new Map()
export function jointRecord(coords,retract){
  const id=coords.slice(0,5).join('_')
  let rows=recent.get(id)
  if(rows)recent.delete(id)
  else{
    const blocks=jointData.get(coords[0]+'_'+coords[1])
    if(!blocks||!Object.hasOwn(blocks,id))throw Error('卧推张力块缺失 '+id)
    rows=decodeBlock(blocks[id])
    if(recent.size>=64)recent.delete(recent.keys().next().value)
  }
  recent.set(id,rows)
  return rows[phases.indexOf(coords[8])*retractions.length+retractions.indexOf(retract)]
}
