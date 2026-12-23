"""Loopback-only measurement harness. One persistent OpenSim state per process."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'

from pathlib import Path
import argparse
import json
from time import perf_counter as clock
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
from strength import stronger, new_model, upstream, fit, osIM, geometry, conic, replay
from recruitment import make_engine, prepare_pose


class Direct:
    def __init__(self,root,fast=False):
        self.builder=None
        if fast:
            from bench_probe import build
            self.builder=build
        self.rmr,_=upstream(root)
        osIM.Logger.setLevelString("error")
        self.rig=new_model(root)
        self.state=self.rig.initSystem()
        self.model=new_model(root)
        self.load=osIM.PrescribedForce()
        self.load.setName("hand_load")
        self.load.setBodyName("/bodyset/hand")
        self.load.setForceIsInGlobalFrame(True)
        self.load.setPointIsInGlobalFrame(True)
        self.load.setPointFunctions(*(osIM.Constant(0.) for i in range(3)))
        self.load.setForceFunctions(*(osIM.Constant(x) for x in [-490.5,0.,0.]))
        self.model.addForce(self.load)
        self.engine=make_engine(self.model,self.rmr)
        self.points=[osIM.Constant.safeDownCast(self.load.getPointFunctions().get(i)) for i in range(3)]
        self.index=0

    def solve(self,req):
        start=clock()
        frame=req['target']
        phase=frame['phase']
        neutral={0.51:np.asarray(req['neutralBottom']),phase:np.asarray(req['neutral'])}
        if (not 0<=phase<=1 or not -25<=frame["retract"]<=20
                or frame['elevation_shift']!=-5
                or any(p.shape!=(4,3) or not np.isfinite(p).all() or abs(p).max()>2
                       for p in [*neutral.values(),np.asarray(frame['points'])])):
            raise ValueError('input')
        pose=next(fit(self.rig,[frame],state=self.state,neutral=neutral,adapt_reach=True,try_root=self.builder is not None))
        t1=clock()
        self.index+=1
        for c,v in zip(self.points,pose.bar,strict=True):
            c.setValue(float(v))
        f=prepare_pose(self.model,self.rmr,self.engine,self.index,pose,490.5,builder=self.builder)
        t2=clock()
        gh,limb,arms,_=geometry(f)
        external=limb+np.cross(pose.bar-gh,[-490.5,0.,0.])
        t3=clock()
        # One requested working strength. No grid generation or capacity sweep.
        variant=stronger(f,2.5)
        x=conic(variant)
        active=x[:33]*variant.active
        t4=clock()
        metrics=replay(variant,x)
        residual=float(np.linalg.norm((active+f.passive)@arms+external))
        if residual>=1e-4 or metrics['reserve_Nm']>1e-8:
            raise ValueError(('moment residual',residual))
        end=clock()
        return dict(activeN=active.tolist(),elbowNm=float(metrics['elbow_Nm']),
                    reactionN=float(metrics['gh_N']),residualNm=residual,
                    lowerMm=pose.audit['lower_mm'],flexDeg=float(np.degrees(pose.q[15])),
                    ikMm=pose.audit['ik_error_mm'],
                    ms=dict(ik=1000*(t1-start),system=1000*(t2-t1),
                            geometry=1000*(t3-t2),optimize=1000*(t4-t3),
                            verify=1000*(end-t4),compute=1000*(end-start)))


class Endpoint(BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    disable_nagle_algorithm=True
    def log_message(self,*a): pass

    def do_POST(self):
        if self.path!='/solve':
            return self.send_error(404)
        n=int(self.headers.get('Content-Length',0))
        if not 0<n<=8192:
            return self.send_error(400)
        try:
            result=self.server.engine.solve(json.loads(self.rfile.read(n)))
            code=200
        except (ValueError,TypeError,KeyError,RuntimeError,StopIteration) as exc:
            code,result=422,dict(error=type(exc).__name__,reason=str(exc)[:160])
        body=json.dumps(result,allow_nan=False,separators=(',',':')).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument("--fast",action="store_true")
    args=parser.parse_args()
    with HTTPServer(('127.0.0.1',0),Endpoint) as server:
        server.engine=Direct(args.root.resolve(),args.fast)
        print(server.server_port,flush=True)
        server.serve_forever()
