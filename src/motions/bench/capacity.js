// The solver uses native model units. UI and new saves use a 100 kg working reference.
export const strengths=Object.freeze([1,1.5,2,2.5,3]) // earlier files and offline loads
export const defaultStrength=2.5
export const ratios=Object.freeze(Array.from({length:13},(_,i)=>(8+i)/10))
export function strengthForRatio(ratio){
  if(!ratios.includes(ratio))throw Error('模型力量应为 0.8× 至 2×，步长 0.1×')
  return Math.round(ratio*10)/4
}
export const capacities=Object.freeze([...new Set([...strengths,...ratios.map(strengthForRatio)])])
export function ratioForStrength(strength=defaultStrength){
  if(!capacities.includes(strength))throw Error('模型力量档位无效')
  return Math.max(ratios[0],strength/defaultStrength)
}
export function minimumRatio(need){
  return ratios.find(r=>strengthForRatio(r)>=need)
}
export function readStrength(x){
  if(!strengths.includes(x))throw Error('模型力量档位无效')
  return x
}
