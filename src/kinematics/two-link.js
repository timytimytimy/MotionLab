import {Vector3,Quaternion,Matrix4} from 'three'

// Intersection of two spheres. The pole chooses a point on the elbow/knee circle.
export function bend(start,end,a,b,pole){
 const axis=end.clone().sub(start),d=axis.length()
 if(!(d>1e-8&&d<=a+b+1e-8&&d>=Math.abs(a-b)-1e-8))throw RangeError('末端超出双节肢体活动范围')
 axis.divideScalar(d)
 const along=(a*a+d*d-b*b)/(2*d)
 const r=Math.sqrt(Math.max(0,a*a-along*along))
 const off=pole.clone().sub(start)
 off.addScaledVector(axis,-off.dot(axis))
 if(off.lengthSq()<1e-16&&r>1e-7)throw RangeError('缺少关节弯曲方向')
 return start.clone().addScaledVector(axis,along).addScaledVector(off.normalize(),r)
}
function basis(a,b){
 const x=a.clone().normalize(),z=new Vector3().crossVectors(x,b).normalize()
 return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(x,z.clone().cross(x),z))
}
export function orient(a,b,u,v){
 return basis(u,v).multiply(basis(a,b).invert())
}
