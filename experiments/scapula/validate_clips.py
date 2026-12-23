"""Generate dense reference runs, evaluate held-out times and build offline examples."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess

from bench_direct import Direct, np
from bench_clips import Paths, channels, clips, adaptive, ABS, STEPS

HERE = Path(__file__).resolve().parent
PRESETS = 'optimal narrow wide still neutralScapula tucked open wrist'.split()


def initialize(root):
    global worker
    worker = Direct(root, True)


def solve(q):
    try:
        return worker.solve(q)
    except (ValueError, RuntimeError) as e:
        return dict(error=str(e)[:250])


def stats(data):
    return dict(mean=float(np.nanmean(data)), p95=float(np.nanpercentile(data,95)),
                max=float(np.nanmax(data)))


def matrix(rows):
    return np.array([channels(r) or [np.nan]*36 for r in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--reuse',action='store_true',help='Use saved dense solves only if the solver is unchanged')
    parser.add_argument('--pack',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    records, report = [], {}
    paths = Paths()
    try:
        with ProcessPoolExecutor(max_workers=4,initializer=initialize,initargs=(args.root.resolve(),)) as pool:
            for name in ['live']+PRESETS:
                file=args.out/(name+'.json')
                case=paths.get(preset=name) if name!='live' else None
                if args.reuse:
                    rows=json.loads(file.read_text())
                else:
                    qs=case['queries'] if case else json.loads(subprocess.check_output(
                        ['node',HERE/'bench_inputs.mjs']))['playback']
                    rows=list(pool.map(solve,qs,chunksize=4))
                    file.write_text(json.dumps(rows,allow_nan=False))
                truth=matrix(rows)
                if name=='live':
                    assert len(rows)==240 and np.isfinite(truth).all()
                    live=truth
                    jump=abs(np.diff(live,axis=0)).max(axis=0)
                    report[name]=dict(maxJumpN=jump[30],maxStepMm=jump[34],
                        maxStepDeg=max(abs(np.diff([r['flexDeg'] for r in rows]))),
                        maxResidualNm=max(r['residualNm'] for r in rows))
                    assert jump[30] < 120 and jump[34] < 3 and report[name]['maxStepDeg'] < 3
                    continue
                assert len(rows)==STEPS+1
                read=lambda indices:[channels(rows[i]) for i in indices]
                grid, ids, _=list(adaptive(STEPS,read,ABS))[-1]
                err=abs(grid-truth)
                missed=~np.isfinite(truth[:,0])
                assert not np.isfinite(grid[missed]).any()
                info=report[name]=dict(solves=len(ids),failed=int(sum(missed)),
                    gaps=int(np.isnan(grid[:,0]).sum()), errorN=stats(err[:,:33]))
                out=list(clips(read))[-1]
                if name=='optimal':
                    diff=abs(live-np.array(out['frames'][:-1]))
                    info.update(liveErrorN=stats(diff[:,:33]),longHeadErrorN=stats(diff[:,30]),
                                elbowErrorNm=stats(diff[:,33]))
                    assert diff[:,:33].max()<15 and diff[:,33].max()<.5
                records.append(dict(parameters=case['parameters'],frames=out['frames']))
    finally:
        paths.close()
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2))
    if args.pack:
        dest=HERE.parents[1]/'src/motions/bench/verified-clips.json'
        dest.write_text(json.dumps(records,separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
