// Same transverse pads as the standing contact model, in metres.
// Sites are the heel and forefoot centres, not the edges of a second pad.
export function soleOffset(id,toe,scale){
 const half=.038*scale
 return [half*Math.cos(toe),0,(id==='foot-l'?-1:1)*half*Math.sin(toe)]
}
