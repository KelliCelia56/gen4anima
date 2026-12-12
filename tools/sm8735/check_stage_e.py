"""Verify the exact SM8735 GPU acceptance vector and quantify real device captures."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image

from lora_merge import Merge, V5

PROMPT = "a red fox sitting under a pine tree, snow, soft sunlight, anime illustration"
REF = Path(__file__).resolve().parents[2] / "docs/sm8735/stage-d"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_rgb(path):
    with Image.open(path) as im:
        require(im.format == "PNG", path)
        im.load()
        return np.asarray(im.convert("RGB"))


def compare(a, b):
    require(a.shape == b.shape, "PSNR requires identical dimensions")
    diff = a.astype(float) - b
    mse = np.mean(diff ** 2)
    return dict(psnr_db=round(float(10 * math.log10(255**2 / mse)), 4) if mse else None,
                mae=round(float(np.mean(abs(diff))), 4), max_abs=int(np.max(abs(diff))),
                exact=not bool(mse))


def verify(root, expected, ref, offline=False):
    def read(file):
        return (root / file).read_text(encoding="utf-8-sig", errors="replace")

    job, sd, args, mem = map(read, ("job.log", "sdcli.log", "args.txt", "memory.tsv"))
    argv = args.splitlines()

    def find(pattern, data=sd):
        m = re.search(pattern, data)
        require(m, f"{root.name} missing {pattern}")
        return m.group(1)

    def duration(name):
        return float(find(re.escape(name) + r" completed, taking ([\d.]+)s"))

    require("sd-cli rc=0" in job and read("gpu.exit").strip() == "0", "exit code")
    require("[E]" not in sd and "ran out of memory" not in sd and
            "skipping incompatible" not in sd, "runtime error")
    w, h = (int(argv[argv.index(key) + 1]) for key in ("-W", "-H"))
    require((w, h) in [(512, 768), (768, 1024)], "size")
    for opt, value in {
        "--backend": "te=cpu,diffusion=GPUOpenCL,vae=GPUOpenCL",
        "--type": "f16", "--steps": "4", "--cfg-scale": "1.0", "--sampling-method": "euler",
        "--scheduler": "discrete", "--flow-shift": "3", "-s": "12345",
        "-p": PROMPT + ("" if offline else "<lora:anima_turbo_4step_v5:1.0>"),
    }.items():
        require(argv[argv.index(opt) + 1] == value, opt)
    require("--mmap" in argv and "--vae-tiling" in argv, "memory options")
    require("get_sigmas with discrete scheduler" in sd and "sampling using Euler" in sd
            and "seed 12345" in sd, "sampler")
    applied = re.findall(r"E_APPLIED (\S+)", sd)
    if offline:
        require(not applied and "apply lora at runtime" not in sd and
                argv[argv.index("--diffusion-model") + 1].endswith("/anima-v5-control.safetensors"), "offline probe")
    else:
        require("apply lora at runtime" in sd and
                "E_COVERAGE total=1347 used=1347 skipped=0 multiplier=1" in sd and
                "(1347 / 1347) LoRA tensors have been applied" in sd, "LoRA stats")
        require(len(applied) == 1347 and set(applied) == expected,
                f"LoRA keys differ: {sorted(set(applied) ^ expected)[:8]}")
    require("Adreno(TM) 825" in sd and "libOpenCL_adreno.so" in mem and "/dev/kgsl-3d0" in mem,
            "Adreno dispatch")
    uid = int(find(r"# Uid:\s+(\d+)", mem))
    domain = find(r"domain=([^\s]+)", mem)
    require("selinux=Enforcing" in mem and "libsdcli_gpu.so" in mem, "observer")
    pid = read("gpu.pid").strip()
    require(f"# pid={pid} " in mem and f"sd-cli pid={pid}" in job, "observer pid")
    if "app-run-" in root.name:
        logcat = read("logcat.log")
        require(uid >= 10000 and "u:r:untrusted_app_34:" in domain and f"uid={uid}" in logcat
                and " rc=0" in logcat, "expected ordinary test UID")
    else:
        require(uid == 0, "expected root CLI")
        if "job rc=0" not in job:
            # The initial launcher counted whole graphs and rejected segmented
            # execution after successful sampling. Require a separate replay of
            # the new gate, and still validate the complete dispatch trace below.
            require("job rc=72" in job and "GPU dispatch check failed" in job
                    and f"{root.name} rc=0" in read("recheck.log"), "unverified launcher error")
    # Ignore auto-selection benchmark graphs that run before new_sd_ctx returns.
    generated = sd.split("E_SETUP", 1)[1]
    graph = re.compile(r"E_GRAPH backend=(\w+) nodes=(\d+) matmul=(\d+) flash=(\d+) max_mnk=(\d+),(\d+),(\d+)")
    te, rest = generated.split("get_learned_condition completed", 1)
    dit, vae = rest.split("sampling completed", 1)
    graphs = [graph.findall(x) for x in (te, dit, vae)]
    n = w * h // 256
    require(any(g[0] == "CPU" and int(g[2]) > 0 for g in graphs[0]), "CPU TE")
    require(all(g[0] == "OpenCL" for g in graphs[1] + graphs[2]), "unexpected DiT or VAE fallback")
    steps = []
    pos = 0
    while pos < len(graphs[1]):
        g = graphs[1][pos]
        if not offline and g[2:4] == ("88", "0"):
            group = graphs[1][pos:pos + 30]
            require(len(group) == 30 and g[4:] == (str(n), "2048", "68")
                    and all(b[2:] == ("52","0",str(n),"8192","2048") for b in group[1:29])
                    and group[-1][2:] == ("5","0",str(n),"64","2048"), "broken split step")
        else:
            group = [g]
            require(g[4:] == (str(n),"8192","2048"), "full Anima graph size")
        ops = sum(int(op[2]) for op in group)
        fa = sum(int(op[3]) for op in group)
        require((ops,fa) in ((651,0),(515,68)) if offline else (ops,fa) in ((1549,0),(1413,68)),
                f"unexpected step matmul/flash counts {ops}/{fa}")
        steps.append((len(group),ops,fa))
        pos += len(group)
    require(len(steps) == 4, "four Adreno DiT steps")
    tiles = int(find(r"processing (\d+) tiles", vae))
    require(tiles == len(graphs[2]) and all(int(g[2]) > 0 for g in graphs[2]), "OpenCL VAE")
    pixels = read_rgb(root / "result.png")
    require(pixels.shape == (h, w, 3) and pixels.std() > 10, "invalid image")
    digest = sha256((root / "result.png").read_bytes()).hexdigest()
    require(digest in job or ("job rc=72" in job and digest in read("recheck.log")), "job SHA")
    if uid:
        require("sha256=" + digest in logcat, "App SHA")
    rows = [line.split() for line in mem.splitlines() if line and line[0].isdigit() and len(line.split()) == 12]
    require(len(rows) > 10, "too few memory samples")

    def peak(i):
        return max(int(x[i]) for x in rows if x[i].isdigit())

    require(peak(7) == 0 and peak(5) > 0, "check KGSL user/kernel allocation accounting")
    metrics = dict(run=root.name, pid=int(pid), uid=uid, domain=domain, size=[w,h], seed=12345,
                   prompt=PROMPT, cfg=1, steps=4, lora="fused" if offline else "at_runtime",
                   lora_keys=len(applied), dit_graphs=len(graphs[1]), dit_mnk=[n,8192,2048],
                   dit_segments=[s[0] for s in steps], dit_mm=[s[1] for s in steps],
                   dit_flash=[s[2] for s in steps], vae_tiles=tiles,
                   context_s=float(find(r"E_SETUP context_ms=([\d.]+) ok=1"))/1000,
                   lazy_tensor_load_s=list(map(float,re.findall(r"loading tensors completed, taking ([\d.]+)s",sd))),
                   lora_s=0 if offline else duration("apply_loras"), te_s=duration("get_learned_condition"),
                   sampling_s=duration("sampling"), vae_s=duration("decode_first_stage"),
                   generate_s=float(find(r"generate_image completed in ([\d.]+)s")),
                   total_s=int(find(r"sd-cli rc=0 elapsed_ms=(\d+)",job))/1000,
                   rss_kib=int(find(r"E_RSS maxrss_kib=(\d+)")), vmhwm_kib=peak(2),
                   swap_kib=peak(3), kgsl_kernel_max_bytes=peak(5), kgsl_user_max_bytes=peak(7),
                   kgsl_kernel_sample_bytes=peak(4), samples=len(rows), png=digest,
                   gray_std=round(float(pixels.mean(axis=2).std()),3))
    if w == 512:
        for key, path in ref.items():
            metrics[key] = compare(pixels, read_rgb(path))
    if "job rc=72" in job:
        require(30 in metrics["dit_segments"], "not a segmented run")
        metrics.update(launcher_rc=72, recheck_rc=0)
    (root / "report.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(metrics))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--offline", type=Path)
    args = ap.parse_args()
    m = Merge(args.models / "Anima-base-v1.0/anima-base-v1.0.safetensors", str(args.models / "LoRAs" / V5))
    keys = {"lora.model.diffusion_model." + name + "." + role
            for name in m.groups for role in ("alpha","lora_down","lora_up")}
    references = {"fp32": REF / "turbo-fp32.png", "npu": REF / "turbo-v5.png"}
    if args.offline:
        verify(args.offline, keys, references, True)
        references["offline"] = args.offline / "result.png"
    for run in args.runs:
        verify(run, keys, references)
