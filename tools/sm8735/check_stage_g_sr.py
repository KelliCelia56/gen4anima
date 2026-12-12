"""Compare tiled on-device RGB to the full-context FP32 reference."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
for scale in (2, 4):
    ref = np.asarray(Image.open(root / f'ref{scale}.png').convert('RGB'))
    out = np.fromfile(root / f'out{scale}.rgb', dtype=np.uint8).reshape(ref.shape)
    Image.fromarray(out).save(root / f'htp{scale}.png')
    d = out.astype(np.float32) - ref
    # Measure the middle of each tile overlap separately from the interior.
    h, w, _ = d.shape
    band = np.zeros((h, w), bool)
    for axis, n, count in [(band.T, 512, 5), (band, 768, 7)]:
        starts = np.rint(np.linspace(0,n-128,count)).astype(int)
        for lo, hi in zip(starts, starts[1:]):
            mid = (lo+hi+128)*scale//2
            axis[mid-4*scale:mid+4*scale] = True
    print(f'x{scale} {w}x{h} PSNR={20*np.log10(255/np.sqrt((d*d).mean())):.4f} dB '
          f'MAE={abs(d).mean():.4f} bias={d.mean((0,1),dtype=np.float64)} '
          f'seam_MAE={abs(d[band]).mean():.4f} interior_MAE={abs(d[~band]).mean():.4f}')
