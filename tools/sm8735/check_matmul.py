"""Independent, full-output NumPy reference for replay_matmul.sh."""
from pathlib import Path
import argparse
import hashlib
import re
import time
import numpy as np


def require(ok, what):
    if not ok:
        raise ValueError(what)


def check(path, dtype, m, k, n, span):
    log = (path / "create.log").read_text()
    status = (path / "status.log").read_text()
    for name in ("graphFinalize", "contextGetBinary", "setPowerConfig", "destroyPowerConfigId"):
        require(f"{name} rc=0x0 " in log or f"{name} rc=0x0\n" in log, name)
    require("done exit=0" in log and "create rc=0" in status, "probe failed")
    require(f"dtype={dtype} m={m} k={k} n={n} seed=12345 " in log, "graph mismatch")
    for line in (path / "hashes.sha256").read_text().splitlines():
        digest, name = line.split()
        require(hashlib.sha256((path / name).read_bytes()).hexdigest() == digest, name)
    samples = [float(v) for v in re.findall(r"graphExecute i=\d+ warmup=0 rc=0x0 ms=([\d.]+)", log)]
    require(len(samples) == 41 and min(samples) > 0, "incomplete timed loop")
    median = float(np.median(samples))
    a16 = dtype == "w8a16"
    code, zp, divisor = ("<u2", 32768, 32768) if a16 else ("i1", 0, 128)
    require(f" sy={span/divisor:.10g} zp={zp}" in log, "wrong output scale, check --range64")
    typ = "QNN_DATATYPE_" + ("UFIXED_POINT_16" if a16 else "SFIXED_POINT_8")
    direct = (path / "direct.raw").read_bytes()
    pids = set()
    for i in (1, 2):
        pid = re.search(fr"reload{i} pid=(\d+) rc=0 ", status).group(1)
        pids.add(pid)
        out = path / f"out{i}"
        require(f"qnn-net-run pid:{pid}" in (path / f"reload{i}.log").read_text(), "pid")
        require((out / "execution_metadata.yaml").read_text().count(typ) == 2, "I/O type")
        require((out / "Result_0/y_native.raw").read_bytes() == direct, "reload mismatch")
    require(len(pids) == 2, "expected two distinct processes")
    x = np.fromfile(path / "x.raw", code).astype(np.float64).reshape(m, k)
    w = np.fromfile(path / "w.raw", "i1").astype(np.float64).reshape(k, n)
    raw = np.frombuffer(direct, code).reshape(m, n)
    y = (raw.astype(np.float64) - zp) * (span / divisor)
    start = time.perf_counter()
    ref = ((x - zp) / divisor) @ (w / 128)
    cpu_ms = (time.perf_counter() - start) * 1000
    require(np.isfinite(y).all() and np.any(y) and np.any(ref), "invalid or zero output")
    err = y - ref
    norm = np.linalg.norm(ref)
    rel = np.linalg.norm(err) / norm
    cos = np.vdot(ref, y) / (norm * np.linalg.norm(y))
    limits = np.iinfo(code)
    clips = np.count_nonzero((raw == limits.min) | (raw == limits.max))
    # Compare with the unrounded reference even for the saturation diagnostic.
    step = span / divisor
    outside = np.count_nonzero((ref < (limits.min-zp)*step) | (ref > (limits.max-zp)*step))
    print(f"{path.name} MKN={m}x{k}x{n} n={y.size} nonzero={np.count_nonzero(y)} "
          f"rails={clips} outside={outside} max_abs={np.max(np.abs(err)):.9g} rel_L2={rel:.9g} cos={cos:.10f} "
          f"min_ms={min(samples):.6f} p50_ms={median:.6f} mean_ms={np.mean(samples):.6f} "
          f"p95_ms={np.percentile(samples,95):.6f} TOPS={2*m*k*n/median/1e9:.6f} "
          f"cpu_ref_ms={cpu_ms:.2f} reloads=2 identical=1 sha256={hashlib.sha256(direct).hexdigest()}")
    require(cos >= 0.995 and rel < 0.1, "poor agreement with CPU reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--range64", action="store_true", help="first run before widening the large output")
    args = parser.parse_args()
    root = args.run
    for shape, dims in (("small", (32, 64, 128, 16)), ("mid", (512, 1024, 1024, 64)),
                        ("large", (1536, 2048, 2048, 64 if args.range64 else 80))):
        for dt in ("w8a16", "w8a8"):
            check(root / f"{dt}-{shape}", dt, *dims)
