"""Fit the HM08 display head to the supplied 3-view portrait (2048 x 682).
Does not change the bone, neck attachment, mesh topology or simulated mass.
Run with the reference sheet as the sole argument, after building male-head.json.
"""
import base64
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator,LinearNDInterpolator
from scipy.ndimage import gaussian_filter,map_coordinates

data=json.loads(Path('assets/male-head.json').read_text())
def decode(key,dtype):
    return np.frombuffer(base64.b64decode(data[key]),dtype).reshape(-1,3).astype(float)
def encode(x):
    return base64.b64encode(x.tobytes()).decode()
def smooth(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)
def bell(x,width):
    return np.exp(-(x/width)**2)
def mix(a,b,f):
    return a+(b-a)*np.clip(f,0,1)[...,None]

scale=np.array([171.5,230,217])
origin=np.array([0,640,-52])
p=decode('position','<i2')/20000*scale+origin
c=decode('color','u1')
skin,hair=16522,18836
assert p.shape==c.shape==(hair+174*47,3)
im=np.asarray(Image.open(sys.argv[1]).convert('RGB'),dtype=float)
assert im.shape==(682,2048,3)
def sample(x,y):
    return np.stack([map_coordinates(layer,[y,x],order=1,mode='nearest')
                     for layer in im.transpose(2,0,1)],axis=-1)

# Millimetre coordinates in the source head before normalization.
# Apply consistent displacements to secondary surfaces (brows, lips, eyes).
x,h,z=p[:hair].copy().T
u=np.abs(x)
front=smooth((z-54)/55)
jaw=bell(h-681,31)*smooth((z-13)/44)
chin=bell(h-660,21)*bell(u,30)*front
cheek=bell(h-739,18)*bell(u-45,19)*front
brow=bell(h-777,9)*bell(u-26,25)*front
nose=bell(h-729,17)*bell(u,16)*front
lips=bell(h-693,12)*bell(u,25)*front
p[:hair,0]+=np.sign(x)*(
    jaw*(5.95*bell(u-46,21)+1.45*bell(u-24,14))*smooth((u-3)/23)
    +chin*.104*u+cheek*.9-1.1*bell(h-710,18)*bell(u-57,11)*front
    +lips*.1*u)
p[:hair,1]+=(
    (3.45+3.5*smooth(u/32))*smooth((696-h)/49)*front*bell(u,52)
    +.85*jaw*bell(u-47,16)
    +2.9*nose+1.2*lips-2.1*bell(u-24,7)*bell(h-694,10)*front
    -brow*2.3*bell(u-14,16))
p[:hair,2]+=(
    6.2*chin-2.45*bell(u,3.4)*bell(h-654,9)*front
    +2.4*cheek-3.6*bell(h-709,17)*bell(u-42,13)*front
    +3.65*brow+1.2*bell(h-746,23)*bell(u,7)*front
    -1.25*lips-.45*bell(h-680,4)*bell(u,14)*front)
# Narrow the lid opening around the corneal centre, preserving the iris.
dy=h-763.8
socket=bell(u-31,16)*bell(dy,8)*smooth((z-107)/22)
p[:hair,1]-=.245*dy*socket
p[:hair,1]-=1.3*bell(h-771,5)*bell(u-31,17)*front
p[:hair,2]-=1.7*socket
# Original head units to pixel landmarks, with frontal and profile samples.
# Symmetric lighting keeps the three-dimensional shading free to rotate.
X,Y,Z=p[:skin].T
U=np.abs(X)
y0=h[:skin]
v=PchipInterpolator([638,648,664,680,693,703,713,727,742,755,764,777,800,821,870],
    [527,513,480,439,408,384,360,341,309,276,257,232,175,123,10])(y0)
d=U*2.32
frontal=(sample(350+d,v)+sample(350-d,v))*.5
three=sample(1102-1.91*U+1.66*(Z-133),v)
profile=sample(1847+(Z-118)*2.39,v)
side=smooth((U-47)/17)*smooth((Z-53)/38)*(1-smooth((Z-103)/20))
match=mix(frontal,three,smooth((U-36)/17))
match=mix(match,profile,side*.56)
# Suppress the plate background, cast shadows and dark hair at the temples.
clean=smooth((match[:,0]-97)/58)
periphery=smooth((U-41)/12)
match=mix(match,[184,124,97],(1-clean)*periphery)
match=mix(match,[182,122,94],smooth((y0-785)/18)*.65)
# Keep eyelid and nostril occlusion and the independent corneal layers.
weight=smooth((Z-58)/50)*(1-smooth((U-61)/8))*smooth((Y-644)/17)*(1-smooth((Y-813)/10))
weight*=1-.85*smooth((U-17)/22)*smooth((693-Y)/31)
weight*=1-.7*bell(y0-694,6)*bell(U-24,6)
weight*=1-.92*bell(U-31,15)*bell(y0-764,6)
weight*=1-.6*bell(y0-719,6)*bell(U-12,8)
weight*=1-.85*bell(U-31,22)*bell(y0-777,6)
c[:skin]=mix(c[:skin]*[.93,.905,.89],match*[1.08,1.10,1.07],.7*weight)
c[:skin]=mix(c[:skin],[78,45,37],.29*bell(U-29,19)*bell(y0-770,6)*weight)
# Darken the brows and cool the iris without tinting the whites of the eyes.
for start in [skin,17637]:
    iris=c[start:start+864]
    dark=iris[:,0]<110
    iris[dark]*=[.55,1.04,1.34]
    c[start+912:start+1115]*=[.83,.82,.8]

# Rebuild hair along the scalp with a lower, swept part and fuller temples.
x,h,z=p[:skin].T
u=np.abs(x)
A = np.array([0, 771, 47])
unit = np.array([74, 99, 99])
P = (p[:skin] - A) / unit
D = np.linalg.norm(P, axis=1)
az = np.arctan2(P[:, 0], P[:, 2])
inc = np.arccos(np.clip(P[:, 1] / D, -1, 1))
keep = (
    (h > 679)
    & ((z < 28) | (h > 778) | (z > 84) | (u < 64))
    & ((h > 772) | (z < 88))
    & ((h > 761) | (z < 26) | (u < 60))
)
az, inc, D = az[keep], inc[keep], D[keep]
a = np.r_[az, az - 2 * np.pi, az + 2 * np.pi]
interp = LinearNDInterpolator(np.array([a, np.tile(inc, 3)]).T, np.tile(D, 3), fill_value=1)
N = 174
M = 47
ang, time = np.meshgrid(np.arange(N) * 2 * np.pi / N - np.pi, np.linspace(0, 1, M) ** 1.29)
degrees = abs(ang) * 180 / np.pi
limit=PchipInterpolator(
    [0,12,24,36,43,50,58,64,68,72,76,81,90,97,107,115,129,142,159,180],
    [827,831,831,824,816,800,782,760,742,735,749,765,774,768,743,712,691,686,683,682])(degrees)
limit+=3.5*np.sin(ang*4.9)+.65*np.sin(ang*19)+.25*np.sin(ang*46)
edge = np.arccos(np.clip((limit - A[1]) / unit[1], -1, 1))
theta = 0.001 + (1 - time) * edge
sc = interp(ang, theta)
sc = gaussian_filter(sc, (1.0, 1.3), mode=["nearest", "wrap"])
sc = 1 + (sc - 1) * smooth(theta / 0.5)
sc = np.maximum(sc, 0.946)
base = (
    np.stack([np.sin(theta) * np.sin(ang), np.cos(theta), np.sin(theta) * np.cos(ang)], axis=2)
    * sc[:, :, None]
    * unit
)
xx, yy, zz = base.transpose(2, 0, 1)
direction = base / unit**2
direction /= np.linalg.norm(direction, axis=2, keepdims=True)
rim=smooth(time/.11)
temple=bell(abs(ang)-1.3,.48)*bell(yy+4,40)
quiff=bell(xx+8,49)*bell(zz-67,43)*smooth((yy-27)/37)
part=bell(xx-31+.17*(zz-58)-.14*(yy-64),4.6)*smooth((yy-35)/42)
lock=xx+.21*zz+10*np.sin((zz+.56*yy)*.067+xx*.006)
lock+=7*np.sin(.051*xx+.093*yy)
side=yy+.14*zz+4.8*np.sin(.079*zz+.43*ang)+3.3*np.cos(.19*yy+.02*zz)
sweep=smooth((yy-21)/47)
curve=lock*sweep+side*(1-sweep)
wave=(np.cos(.32*curve)+.4*np.cos(.68*curve+.3)+.22*np.cos(1.22*curve))
volume=3.1+rim*(7.4+4*temple+10.5*quiff+1.05*wave-4.65*part)
volume+=np.minimum(0,time-.025)*254
cap=A+base+direction*volume[:,:,None]
cap[:,:,0]-=7.4*quiff*rim
cap[:,:,2]+=7*quiff*rim
cap[:,:,0]+=np.sign(xx)*rim*bell(yy,39)*bell(abs(ang)-1.67,.47)*5
cap[:,:,1]-=rim*4.6*smooth(yy/95)
shade=8.9*wave+5*np.sin(2*curve)+4*quiff-18*part+3*np.cos(ang*79)
shade+=6*bell(xx-28,28)*bell(zz-66,33)*rim
tint=np.array([47,39,38])+shade[:,:,None]
tint=mix(tint,[115,77,58],.42*(1-smooth(time/.1)))
p[hair:]=cap.reshape(-1,3)
c[hair:]=tint.reshape(-1,3)
# Keep the nape and hair inside the posterior head envelope of the rig.
# Fit once in bind space, with no motion-specific offsets during playback.
p[:,2]+=13.15*smooth((14-p[:,2])/78)
out=(p-origin)/scale*20000
assert np.isfinite(out).all() and abs(out).max()<32767 and np.isfinite(c).all()
data['position']=encode(out.round().astype('<i2'))
data['color']=encode(c.round().clip(0,255).astype('u1'))
Path('assets/athletic-head.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
