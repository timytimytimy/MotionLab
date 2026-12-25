import {boot} from '../../../../packages/adapter-opensim/worker.js'
import {makeOpenSim} from './solver.js'
import {queries} from '../solve-queries.js'

boot({makeOpenSim,queries,pack:r=>[...r.y,r.elbow,r.lower,r.gh]})
  .catch(error=>self.postMessage({error:String(error)}))
