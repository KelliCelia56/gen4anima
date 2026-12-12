"""Local 8-bit full-frame metrics. Images must have matching dimensions."""
from pathlib import Path
import numpy as np
from PIL import Image
import sys

g=Path(sys.argv[1])
docs=Path(__file__).resolve().parents[2]/'docs'/'sm8735'
def compare(a,b):
    x,y=(np.asarray(Image.open(p).convert('RGB'),np.float64) for p in (a,b))
    assert x.shape==y.shape
    d=x-y
    psnr=20*np.log10(255/np.sqrt((d*d).mean())) if d.any() else np.inf
    print(f'{a.stem} vs {b.stem} PSNR={psnr:.4f} dB cos={(x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()):.8f} '
          f'MAE={np.abs(d).mean():.4f} max={abs(d).max():.0f}')
for name in ['stage-d/turbo-v5','stage-e/opencl-512','stage-d/turbo-fp32']:
    compare(g/'short.png',docs/(name+'.png'))
compare(g/'legacy.png',docs/'stage-d/turbo-v5.png')
compare(g/'long.png',g/'cpu4.png')
compare(g/'long.png',g/'q8long.png')
for scale in (2,4):
    if (g/f'legacy-x{scale}.png').exists():
        # Same Stage D input as the raw standalone test. Fast TE produces different pixels.
        compare(g/f'legacy-x{scale}.png',g/'sr'/f'htp{scale}.png')
