"""Prepare exact token-prefix inputs, or check the persistent CPU worker."""
import json
import sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1])
sizes=json.loads((root/"lengths.json").read_text())
for name in ("fox","long","alt"):
    n=sizes[name]
    if sys.argv[2]=="prepare":
        np.fromfile(root/"te0"/(name+".raw"),"<f4",n*1024).tofile(root/(name+".q8.in"))
        continue
    out=np.fromfile(root/(name+".q8"),"<f4").astype(np.float64)
    assert out.size==n*1024 and np.isfinite(out).all() and np.any(out)
    ref=np.fromfile(root/"te3"/(name+".ref"),"<f4",n*1024).astype(np.float64)
    def compare(label,x):
        cos=np.dot(out,x)/(np.linalg.norm(out)*np.linalg.norm(x))
        print(label,n,cos,np.linalg.norm(out-x)/np.linalg.norm(x))
        assert cos>=.99
    compare(name,ref)
    if name=="long" and (root.parent/"cpu4.raw").exists():
        assert (root/"long.ids").read_bytes()==(root.parent/"cpu4.ids").read_bytes()
        compare("cpu4",np.fromfile(root.parent/"cpu4.raw","<f4").astype(np.float64))
