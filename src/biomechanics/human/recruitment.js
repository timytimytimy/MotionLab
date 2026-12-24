export {recruitmentStats,recruitMuscles} from '../../../packages/engine/recruitment.js'

// Fixed mode keeps every muscle's original box, including in the JS fallback.
export const canMatch=(options={},strength=options.power??1,reference=1)=>
 options.mode==='capacity'&&!options.fixedCapacity&&strength>=reference

export function capacityOptions(input){
 const {fixedCapacity=false,backLimit=100}=input
 if(typeof fixedCapacity!=='boolean'||!Number.isInteger(backLimit)||backLimit<20||backLimit>100)
  throw RangeError('固定力量或背伸能力无效')
 return {...(fixedCapacity?{fixedCapacity}:{}),...(backLimit!==100?{backLimit}:{})}
}
