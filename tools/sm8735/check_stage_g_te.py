"""Compare true-token prefixes. Never score padding or allow NaN/all-zero outputs."""
import sys
from pathlib import Path
import numpy as np
import json
root=Path(sys.argv[1])
end=int(sys.argv[2])
ok=True
for item in ("fox","long","alt"):
    n=json.loads((root/"lengths.json").read_text())[item]
    def read(p):
        return np.fromfile(p,np.float32).reshape(512,1024)[:n].astype(np.float64).ravel()
    x=read(root/f"te{end}"/(item+".ref"))
    y=read(root/f"run{end}"/(item+".out"))
    assert np.isfinite(y).all() and np.any(y)
    cos=np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
    rel=np.linalg.norm(x-y)/np.linalg.norm(x)
    print(f"te0..{end} {item} S={n} cos={cos:.8f} rel_L2={rel:.8f} max={abs(x-y).max():.7f}")
    ok &= cos>=(.995 if end==0 else .99)
sys.exit(0 if ok else 1)
