"""Verify complete FP32 outputs. Evaluate delta to avoid a false pass via the residual."""
import argparse
import hashlib
from pathlib import Path
import re
import time
import numpy as np

SHAPES = {"x": (1, 2048, 48, 32), "emb": (1, 2048, 1, 1),
          "lora": (1, 6144, 1, 1), "ctx": (1, 1024, 1, 512)}


def read(path, shape):
    a = np.fromfile(path, "<f4").reshape(shape)
    if not np.isfinite(a).all() or not np.any(a):
        raise ValueError(f"zero or non-finite {path}")
    return a


def check(folder, got):
    x = read(folder / "x.raw", SHAPES["x"]).astype("f8")
    ref = read(folder / "ref.raw", SHAPES["x"]).astype("f8") - x
    delta = got.astype("f8") - x
    if not np.any(delta) or not np.any(ref) or not np.isfinite(delta).all():
        raise ValueError("empty or non-finite block delta")
    err = delta - ref
    cos = np.vdot(delta, ref) / (np.linalg.norm(delta) * np.linalg.norm(ref))
    rel = np.linalg.norm(err) / np.linalg.norm(ref)
    print(f"{folder.name} N={delta.size} nonzero_output={np.count_nonzero(got)} "
          f"ref_delta_norm={np.linalg.norm(ref):.7f} output_delta_norm={np.linalg.norm(delta):.7f} "
          f"max_abs={np.abs(err).max():.9g} rel_delta={rel:.9g} cos_delta={cos:.10f}", flush=True)
    return cos, rel


def timing(run):
    status = (run/"status.log").read_text()
    pids = re.findall(r"pid=(\d+) rc=0 ", status)
    if len(set(pids)) != 2 or "warm/main/reload identical" not in status:
        raise ValueError("The two process runs did not finish successfully")
    hashes = {}
    for line in (run/"hashes.sha256").read_text().splitlines():
        expected, name = line.split()
        path = run / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError("File transfer mismatch for " + name)
        hashes[path.stem] = digest
    if not hashes["cal0"] == hashes["repeat"] == hashes["warm"]:
        raise ValueError("Reload mismatch")
    log = (run/"main.log").read_text()
    for source, n in ((log, 18), ((run/"reload.log").read_text(), 1)):
        for term in ("setPowerConfig rc=0x0", "contextCreateFromBinary rc=0x0", "graphRetrieve rc=0x0",
                     "OpPackage=skipped"):
            if term not in source:
                raise ValueError("Missing evidence for " + term)
        if source.count("graphExecute block=0 rc=0x0") != n:
            raise ValueError("Graph execution failure")
    rows = re.findall(r"graphExecute block=0 rc=0x0 ms=([\d.]+) arm_in_ms=([\d.]+) arm_out_ms=([\d.]+)", log)
    done = re.findall(r"^done ([\d.]+)", log, re.M)
    if len(rows) != 18 or len(done) != 18:
        raise ValueError("Expected 3 warmups, 11 timed, 4 other samples")
    print(f"pids={pids} identical=1 sha256={hashes['cal0']} warmup=3 measured=11")
    times = np.array([(*r, d) for r, d in zip(rows, done)], dtype=np.float64)
    for key, series in zip(("HTP_ms", "ARM_in_ms", "ARM_out_ms", "chain_ms"), times.T):
        data = series[3:14]
        print(f"{key} cold={series[0]:.3f} min={data.min():.3f} p50={np.median(data):.3f} "
              f"mean={data.mean():.3f} p95={np.percentile(data, 95):.3f} max={data.max():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--onnx", type=Path)
    mode.add_argument("--outputs", type=Path, help="files named cal0.raw, hold0.raw etc.")
    ap.add_argument("--names", nargs="+", default=["cal0", "cal1", "cal2", "cal3", "hold0"])
    ap.add_argument("--timing", action="store_true", help="validate run_blk0.sh logs and transferred files")
    args = ap.parse_args()
    if args.timing:
        if not args.outputs:
            ap.error("--timing requires --outputs")
        timing(args.outputs.parent)
    if args.onnx:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        session = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
        print("onnxruntime", ort.__version__, session.get_providers(), flush=True)
    passed = True
    for name in args.names:
        folder = args.samples / name
        if args.onnx:
            inputs = {k: read(folder/(k+".raw"), v) for k, v in SHAPES.items()}
            start = time.perf_counter()
            got = session.run(["y"], inputs)[0]
            print(f"ORT wall_ms={(time.perf_counter()-start)*1000:.3f}", flush=True)
        else:
            got = read(args.outputs/(name+".raw"), SHAPES["x"])
        cos, rel = check(folder, got)
        passed &= (cos >= .99999 and rel < .001) if args.onnx else cos >= .995
    if not passed:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
