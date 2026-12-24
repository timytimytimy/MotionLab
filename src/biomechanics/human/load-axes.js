import {sub,mul,norm,dot,cross,unit} from '../../../packages/engine/motor.js'

// Shared by the inverse-only readout and the muscle target builder.
export function loadAxes(f,s,supine){
 const side=s==='l'?1:-1,at=k=>f.joints[k+'_'+s].world
 const row=k=>f.simulation.inverse.rows[k+'_'+s],M=k=>row(k).momentNm
 const H=at('thigh'),K=at('shin'),A=at('foot')
 const thigh=unit(sub(K,H)),shank=unit(sub(A,K))
 const tilt=Math.atan2(thigh[2],-thigh[1]),toe=f.toe??0
 const ankle=[Math.cos(toe),0,-side*Math.sin(toe)]
 const target=[-M('thigh')[0],-side*(Math.cos(tilt)*M('thigh')[2]+Math.sin(tilt)*M('thigh')[1]),
  -(row('shin').extensionNm??-dot(M('shin'),ankle)),-dot(M('foot'),ankle)]
 const S=at('upper_arm'),E=at('forearm'),W=at('hand')
 const hum=unit(sub(E,S)),fore=unit(sub(W,E)),out=[side,0,0]
 const hinge=cross(hum,fore)
 const elbow=norm(hinge)>.025?unit(hinge):mul(out,supine?1:-1)
 return {side,at,row,M,thigh,shank,tilt,toe,target,S,E,W,hum,fore,out,elbowNm:dot(M('forearm'),elbow)}
}
