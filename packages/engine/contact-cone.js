// Affine contact in kN, assembled from the same muscle ids as equilibrium.
// Mobile supports may add columns for grip forces before the reserve rows.
export function contactCones({rows,projection,reserveN=0},capacity,fixed,columns=[],extra=0){
 const [[bound,linear],...rest]=projection.map(({offset,terms},j)=>{
  const col=Array(capacity.length).fill(0)
  let v=offset
  for(const [k,i] of rows.entries()){
   col[i]=terms[k]*capacity[i]/1000
   v+=terms[k]*fixed[i]
  }
  return [v/1000,col.concat(columns.map(c=>c[j]/1000),Array(extra).fill(0))]
 })
 const cone={bound:bound+reserveN/1000,linear,bias:rest.map(x=>x[0]),A:rest.map(x=>x[1])}
 // A transverse passive restraint must never authorize distraction.
 return reserveN?[cone,{bound,linear,bias:[0],A:[linear.map(()=>0)]}]:[cone]
}
