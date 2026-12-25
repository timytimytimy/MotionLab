import {jointData} from './joint-atlas.js'
import {label,unit,trajectory} from './comparison.js'
import {makeChart as chart} from '../../presentation/chart.js'
export {chartPaths} from '../../presentation/chart.js'
export const makeChart=($,jump)=>chart($,jump,{
  unit,trajectory,
  seriesTitle:key=>label(key)+(unit(key)==='N'?' · 张力变化':' · 力矩变化'),
  signatureFor:({kg,level,shift,side,supported,strength,model,suppress})=>[suppress,kg,level,shift,side,supported,strength,model?.source?.revision,jointData.revision]
})
