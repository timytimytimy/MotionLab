import {recover} from "../../../packages/engine/system.js"
import {recruit} from '../../../packages/optimizer-clarabel/recruit.js'
import {recruitDynamic} from '../../../packages/engine/motor.js'
export {add,sub,mul,cross,norm,dot,unit} from '../../../packages/engine/motor.js'

// Regional endurance coefficients (Frey Law et al.). Isometric priors,
// not a calibration of a heavy concentric or eccentric repetition.
const rates={ankle:[.00589,.00058],knee:[.015,.00149],trunk:[.00755,.00075],
 shoulder:[.0182,.00168],elbow:[.00912,.00094],hand:[.0098,.00064],other:[.0097,.00091]}

export function motor(problem,prev,dt,options){
 return recruitDynamic({recruit,rates},problem,prev,dt,options)
}

export function restBetweenSets(state,seconds){
 return recover(state,seconds,rates,{ankle:15,knee:15,elbow:15,shoulder:15,hand:30})
}
