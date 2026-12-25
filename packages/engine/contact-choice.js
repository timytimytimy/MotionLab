// Treat peak changes smaller than the existing moment acceptance tolerance
// as ties. The governing section may be independent of foot redistribution.
// Compare all simultaneous residuals, keeping work separate from torques.
export function preferContact(current,candidate,tol){
 const work=b=>Math.abs(b.spine?.wall?.error??0)
 if((work(candidate)>.1)!==(work(current)>.1))return work(candidate)<=.1
 if((candidate.unmet>tol)!==(current.unmet>tol)||Math.abs(current.unmet-candidate.unmet)>tol)
  return candidate.unmet<current.unmet
 const residual=b=>Math.hypot(...b.ledger.filter(r=>r.axis!=='abdominalWall').map(r=>r.error))
 return residual(candidate)+tol<residual(current)
}
