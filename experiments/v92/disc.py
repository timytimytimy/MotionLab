"""Static section check and bilateral lift comparison, without fitting any constants."""
import sys,json,numpy as np
from itertools import groupby
from pathlib import Path
from scipy.optimize import root
ref=json.loads(Path('experiments/v92/anchors.json').read_text())
def section(i,N,M,size=1):
    a=(24-10*i/16)*size
    b=(17-7*i/16)*size
    area=np.pi*a*b
    r=.6
    # More points than the engine. Stress integrated independently of the optimizer.
    u=np.sqrt(r*r+(1-r*r)*(np.arange(12)+.5)/12)
    z=np.outer(np.cos(np.arange(48)*np.pi/24),u).ravel()
    def stress(x):
        e=x[0]+x[1]*z
        return 35*e+240*e**3-80*np.minimum(0,e)**2
    def balance(x):
        p=stress(x)
        return [r*r*60*max(x[0],0)+(1-r*r)*p.mean()-N/area,
                (1-r*r)*(p*z).mean()-1000*M/b/area]
    x=root(balance,[N/(area*50),0]).x
    assert max(abs(np.array(balance(x))))<1e-7
    p=stress(x)
    w=(1-r*r)/len(p)
    nucleus=60*max(x[0],0)
    # Integrate only the compressive part for a pressure centre.
    pos=np.maximum(p,0)
    cop=b*w*(z@pos)/(w*pos.sum()+r*r*nucleus)
    return dict(nucleus=nucleus,minimum=p.min(),cop=cop,net=1000*M/N,
                wedgeDeg=np.degrees(np.arctan(x[1]*(10-i/4)*size/b)))
if __name__=='__main__':
    probe=ref['disc']
    for i in [1,3]:
        for theta in probe['anglesDeg']:
            # Isolated V91 preload law evaluated at a prescribed local angle.
            # No additional balance term is known for these specimens.
            M=8*(1-.05*i)*theta/8
            print('1000 N',i,theta,section(i,probe['loadN'],M))
    peaks={}
    for k,g in groupby(map(json.loads,open(sys.argv[1])),lambda r:(r['id'],r['key'],r['name'])):
        if k[0] not in ref['lift']['hipExtensionNm'] or k[1:]!=('base','standard'):continue
        rows=list(g)
        # The knee mass is located at the joint centre.
        def passed(r):
            knee=next(v for v in r['parts'] if v['name']=='knee_l')
            return r['parts'][-1]['pos'][1]>=knee['pos'][1]
        free=[r for r in rows[:31] if not r['plate']]
        print(k,'lift',free[0]['i'],'pass',next(r['i'] for r in free if passed(r)))
        peaks[k[0]]=[]
        for phase in [False,True]:
            span=[r for r in free if passed(r)==phase]
            peaks[k[0]].append(max(r['net']['thigh_l']['momentNm'][0] for r in span))
            print('phase',int(phase)+1,'hip world, L5, L4, compression',
                  max(r['net']['thigh_l']['momentNm'][0] for r in span),
                  *[max(r['discs'][i][j] for r in span) for i,j in [(0,0),(1,0),(0,5)]])
            r=max(span,key=lambda r:r['discs'][0][0])
            print('peak',r['i'],r['q'], 'muscle, pressure, passive, shifted', [r['discs'][0][i] for i in [8,2,3,4]])
            for i,d in enumerate(r['discs'][:2]):print(i,section(i,d[5],d[6]))

    for label,values in [('85% 1RM, cohort',ref['lift']['hipExtensionNm']),('100 kg, simulation',peaks)]:
        print(label,'hip decrease %',(100*(1-np.array(values['sumo-deadlift'])/values['deadlift'])).round(2))
