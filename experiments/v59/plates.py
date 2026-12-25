"""Filtered test vectors only for local replay. Do not publish raw C3D files."""
import sys,glob,numpy as np,ezc3d
from ground import read
from scipy.signal import butter,sosfiltfilt
files=sorted(glob.glob(sys.argv[1]+'/*squat*.c3d'))
for trial,file in enumerate(files):
    m,pos,f=read(file,5)
    if not trial:bw=f[:,2].mean()
    m=m*bw/(m.sum()*9.81)
    a=ezc3d.c3d(file,extract_forceplat_data=True)
    raw=sum(np.cross(q['center_of_pressure'].T/1000,q['force'].T) for q in a['data']['platform'][:2])
    M=sosfiltfilt(butter(4,5,fs=2000,output='sos'),raw,axis=0).reshape(len(f),8,3).mean(1)
    # Right-handed mapping (X,Y,Z) -> (X,Z,-Y).
    transform=lambda x:x[...,[0,2,1]]*[1,1,-1]
    rows=np.c_[transform(pos).reshape(len(f),-1),transform(f),transform(M)]
    assert np.isfinite(rows).all()
    np.r_[m,rows.flatten()].astype('<f8').tofile(sys.argv[2]+'/'+str(trial)+'.bin')
