# Independent V80 reference for L2. Retain the original inverse path and
# sample stencil, intercept before any muscle solve or redistribution.
set -eu
dest=$(mktemp -d)
trap 'rm -rf "$dest"' EXIT
base=$(realpath "$1")
cp -R "$base/src" "$dest/"
for k in vendor packages node_modules package.json assets; do ln -s "$base/$k" "$dest/$k";done
python - "$dest/src/simulation/trial.js" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text()
a=s.index('     coupleContact(f,solve,task,history,dt,policy)')
b=s.index('  if(f.equipment.bar){\n   const d=f.simulation.inverse',a)
s=s[:a]+'''    }
   }
   if(f.error){lost=true;history=previousPatches=undefined;yield conclude(f);continue}
  }else hinge(f,needs,history,dt,policy)
'''+s[b:]
s=s[:s.index('  if(![...b.forces')]+'''  yield conclude(f)
 }
}
'''
p.write_text(s)
PY
bash experiments/v81/run.sh "$dest" "$2" baseline
