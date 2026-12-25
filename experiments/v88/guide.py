from anatomy import *
p=next(x for x in d['meshes'][0]['primitives'] if x['extras']['layer']=='muscles')
v,uv=[read(p['attributes'][k]).astype(float) for k in ['POSITION','TEXCOORD_0']]
cells=(uv[:,0]*512).astype(int)
G=np.array([162.399332,1315.32377,75.57119])
for k in ['supraspinatus','infraspinatus','subscapularis','teres_minor','deltoid_anterior','deltoid_lateral','deltoid_posterior','pectoralis_major_sternocostal','pectoralis_major_clavicular','biceps_brachii_long','coracobrachialis','latissimus_dorsi','biceps_brachii_short','triceps_long','teres_major']:
 r=v[cells==names[k+'_l']]*1000-G
 R=np.linalg.norm(r,axis=1)
 print(k,len(r),np.round(r.min(0)),np.round(r.max(0)),np.round(np.percentile(R,[0,5,10,20,50]),2))
