// Order is part of the on-disk format. Coordinates are cm, degrees, phase %.
export const dimensions=[[46,48,60,68,76,84],[35,55,65,75,80],[0,19,35],[9,16,23],[0,7,15]]
export const phases=[51,62,66,72,78,82,86,90,93,96,98,100]
export const retractions=[-20,-15,-10,-5,0,5,10]
export const gridVersion=1
export function* combinations(axes=dimensions){
  if(!axes.length){yield [];return}
  for(const value of axes[0])
    for(const tail of combinations(axes.slice(1)))yield [value,...tail]
}
