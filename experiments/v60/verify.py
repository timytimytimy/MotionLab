"""Check WASM results against Python OpenSim and native Clarabel. SI units."""
import sys,json,csv,clarabel
import numpy as np
from scipy import sparse
from collections import defaultdict

def load(path):
    return {(r['id'],r['event'],r['i']):r for r in map(json.loads,open(path))}
def qp(x):
    E=np.array(x['E']); n,m=E.shape
    w=np.array(x['weights'],float); g=np.array(x['gradient'])
    if x['reserve']:
        E=np.c_[E,.01*np.eye(n)]
        w=np.r_[w,np.full(n,2.)];g=np.r_[g,np.zeros(n)]
    I=np.eye(m,len(g))
    A=sparse.csc_matrix(np.vstack((E,I,-I)))
    b=np.r_[x['b'],np.ones(m),np.zeros(m)]
    settings=clarabel.DefaultSettings();settings.verbose=False
    sol=clarabel.DefaultSolver(sparse.diags(2*w,format='csc'),g,A,b,[clarabel.ZeroConeT(n),clarabel.NonnegativeConeT(2*m)],settings).solve()
    assert str(sol.status) in ('Solved','AlmostSolved')
    forces=np.array(x['fixed'])+np.clip(sol.x[:m],0,1)*x['capacity']
    return max(abs(forces-x['forces']))
ref,run,fresh=map(load,sys.argv[1:4])
assert len(ref)==len(run)==808 and len(fresh)==404
out=[];err=[];dif=[];ground=[];stats=defaultdict(list)
for key,r in run.items():
    id,event,i=key
    d=r['b'];l=d['l'];w=d['spine'];c=w['discs'][0]
    assert all(r[k]['balanced'] for k in ('closure','gripError','residual'))
    err.append(np.max(abs(np.array(ref[key]['w'])-r['w'])))
    dif.extend(qp(x) for x in r['audit'])
    for a in w['discs']:
        assert abs(a['moment']-a['passive']-a['muscle']-a['pressure']-a['error'])<1e-5
    for s in ['l','r']:
        for j,v in d[s]['joints'].items():
            assert np.max(abs(np.array(v['reactionN'])+v['muscleN']-v['net']))<1e-6
    muscles={x['id']:x['sum'] for x in l['names']+w['names']}
    N=lambda k:muscles[k]
    values=[ref[key]['speed'],r['fy'],r['bar'],w['extra'],w['air'],N('quad'),N('glute'),N('erector_spinae'),N('pectoralis_major_sternocostal'),N('triceps_long')+N('triceps_lateral'),c['moment'],c['passive'],c['pressure'],c['muscle'],c['error'],c['compression'],c['shear'],l['joints']['shin']['total'],l['joints']['upper_arm']['total'],d['fatigue']*100,d['unmet'],w['unmet'],l['deficits']['leg'],l['deficits']['arm'],l['deficits']['wrist']]
    assert np.isfinite(values).all()
    extra=[round(c['stress'][k],4) if abs(c['error'])<=.1 and c['stress'] else '' for k in ['front','rear']]
    margin=d.get('gripMargin')
    out.append([id,'扰动' if event else '对照',i,i*.04,*np.round(values,4),*extra,round(margin,2) if margin!=None else ''])
    if event:
        new=fresh[key]['b']
        assert new['fatigue']==0
        stats[id].append([d['unmet'],abs(c['error']),abs(new['spine']['discs'][0]['compression']-c['compression']),w['extra']])
    if i in ([61,74,91] if id=='bench' else [50] if id=='squat' else [20]):
        print(key,np.round(values[:17],2))
print('frames',len(err),'ID max',max(err),'QP count',len(dif),'max force N',max(dif),'p95',np.percentile(dif,95))
for k,v in stats.items():
    a=np.array(v)
    print(k,'all balanced, L5 balanced',np.sum(a[:,:2]<.1,axis=0),'worst, L5, fatigue delta, flexion',a.max(0).round(3))
assert max(err)<1e-6 and len(dif)==392 and max(dif)<.1
for id,v in stats.items():
    assert np.max(np.array(v)[:,1])<.1
    times={'bench':[61,74,91],'squat':[50],'deadlift':[20],'sumo-deadlift':[20]}[id]
    for i in times: assert v[i][0]<.1,(id,i,v[i])
    assert np.max(np.array(v)[:,2])>0
with open(sys.argv[4],'w',encoding='utf-8-sig') as f:
    writer=csv.writer(f)
    writer.writerow('动作 条件 帧 秒 杠速m每秒 总支撑N 杠铃需求N 附加腰屈度 腹压kPa 左股四N 左臀大N 单侧竖脊N 左胸大胸肋N 左三头N L5需求Nm L5被动Nm L5腹压Nm L5主动Nm L5缺口Nm L5压缩估计N L5剪切估计N 左膝反力估计N 左肩反力估计N 最高疲劳百分比 最大缺口Nm 脊柱最大缺口Nm 左下肢缺口Nm 左肩肘缺口Nm 左腕缺口Nm L5前区MPa L5后区MPa 单手握力余量N'.split())
    for row in out:
        if abs(row[18])>.1:row[19:21]=['','']
        if row[26]>.1:row[21]=''
        if row[27]>.1:row[22]=''
        writer.writerow(row)
