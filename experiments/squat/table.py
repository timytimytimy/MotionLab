from experiment import *
def sample(job):
 rack,i,p=job
 r=static((rack,i,p,100,0,.15))
 if not r:r=static((rack,i,p,100,0,.18))
 assert r
 return r
if __name__=='__main__':
 with ProcessPoolExecutor(4) as pool:
  write('path',list(pool.map(sample,[(k,i,p) for k in ['high','low'] for i in [*range(0,46,3),46,50] for p in (6,12)])))
