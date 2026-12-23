// Planar, static two-point support. Same height, x along the bar, y up.
// Returns forces ON the supports. Positive spread denotes pulling apart.
export function twoSupports({spanM,centerM,weightN,spreadN=0}){
  if(![spanM,centerM,weightN,spreadN].every(Number.isFinite)||spanM<=0||
    weightN<0||Math.abs(centerM)>spanM/2)throw RangeError('载荷中心必须位于两个支点之间')
  const positive=weightN*(.5+centerM/spanM)
  return {positive:[-spreadN,-positive,0],negative:[spreadN,positive-weightN,0]}
}

// Scaling is applied before the solver builds its equilibrium matrix.
export function muscleScales(names,strength,limited=[],fraction=1){
  if(!(Number.isFinite(strength)&&strength>0&&Number.isFinite(fraction)&&fraction>0&&fraction<=1)
      ||limited.some(n=>!names.includes(n)))throw RangeError('肌肉能力参数无效')
  return names.map(n=>strength*(limited.includes(n)?fraction:1))
}
