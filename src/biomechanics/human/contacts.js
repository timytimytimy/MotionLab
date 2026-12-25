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

// All distances in metres, all forces in N, pressure in kPa, angles in rad.
// Symmetric vertical springs at the same bar station in the sagittal plane.
// The grip can pull. The back cannot carry tension.
export function contact({weight=981,preload=0,backK=120000,handK=500,shelf=0}={}){
 if(![weight,preload,backK,handK,shelf].every(Number.isFinite)||weight<=0||backK<=0||handK<=0)throw RangeError('contact')
 const compression=Math.max(0,(weight-2*(preload+handK*shelf))/(backK+2*handK))
 const back=backK*compression,hand=(weight-back)/2
 const deflection=(hand-preload)/handK
 return {hand,back,deflection,compression,gap:Math.max(0,shelf-deflection),
  balance:weight-back-2*hand,closed:back>0}
}
