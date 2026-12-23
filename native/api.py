"""MotionLab bench clip service. All poses are supplied by the authenticated Site."""
import sys
import hashlib
import hmac
import os
import json
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).parent / 'experiments/scapula'))
from bench_service import Direct
from bench_clips import clips, channels, STEPS, GRID
from simulation.trajectory import ClipCache

class Solver:
    def __init__(self, path):
        self.engine = Direct(path.resolve(), fast=True)
        self.lock = threading.Lock()
        self.cache = ClipCache(limit=12)

    def evaluate(self, pose):
        try:
            return channels(self.engine.solve(pose))
        except (RuntimeError, ValueError, StopIteration):
            return None

    def stream(self, data):
        qs, i = data['queries'], data['index']
        if type(i) is not int or not 0 <= i <= 240 or len(qs)!=STEPS+1:
            raise ValueError('bad grid')
        key = hashlib.sha256(json.dumps(qs,allow_nan=False).encode()).digest()
        hit = self.cache.get(key)
        if hit is not None:
            yield dict(hit,cached=True)
            return
        if not self.lock.acquire(timeout=.1):
            raise BlockingIOError
        try:
            first = self.evaluate(data['current'])
            yield dict(index=i,row=first,done=False,engine='OpenSim-4.6')
            known = {int(GRID[i]):first} if GRID[i].is_integer() else {}
            def read(indices):
                return [known[x] if x in known else self.evaluate(qs[x]) for x in indices]
            for part in clips(read):
                if part['done']:
                    part.update(engine='OpenSim-4.6',cached=False)
                    self.cache.put(key,part)
                    print('solved',part['samples'],'knots',flush=True)
                    yield part
                else:
                    yield dict(progress=part['samples'])
        finally:
            self.lock.release()

class Api(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self,*args):
        pass

    def do_GET(self):
        if self.path!='/healthz':
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.end_headers()
        self.wfile.write(b'{"ready":true,"engine":"OpenSim-4.6","schema":1}')

    def do_POST(self):
        if self.path!='/clip' or not hmac.compare_digest(self.headers.get('Authorization','').encode(), self.server.auth):
            return self.send_error(403)
        try:
            length=int(self.headers.get('Content-Length',0))
            if not 0<length<250000:
                return self.send_error(413)
            job=self.server.solver.stream(json.loads(self.rfile.read(length)))
            first=next(job)
        except BlockingIOError:
            return self.send_error(429)
        except (ValueError,TypeError,KeyError,IndexError):
            return self.send_error(422)
        try:
            self.send_response(200)
            self.send_header('Content-Type','application/x-ndjson')
            self.send_header('Cache-Control','no-store, no-transform')
            self.end_headers()
            self.emit(first)
            for packet in job:
                self.emit(packet)
        except (ConnectionError,TimeoutError):
            pass
        finally:
            job.close()

    def emit(self,packet):
        self.wfile.write((json.dumps(packet,separators=(',',':'),allow_nan=False)+'\n').encode())
        self.wfile.flush()

if __name__=='__main__':
    auth=os.environ['MOTIONLAB_TOKEN']
    if len(auth)<32:
        raise ValueError('Missing service credential')
    with ThreadingHTTPServer(('0.0.0.0',int(os.environ.get('PORT','10000'))),Api) as http:
        http.auth=('Bearer '+auth).encode()
        http.solver=Solver(Path('rmr'))
        print('MotionLab OpenSim ready',flush=True)
        http.serve_forever()
