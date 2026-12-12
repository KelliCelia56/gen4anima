"""Verify a complete cold Stage C/D run. Compare PNGs and all denoiser responses."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(root, ref):
    job, anim, sd = [(root / (name + ".log")).read_text(encoding="utf8", errors="replace")
                     for name in ("job", "animad", "sdcli")]
    def capture(pattern, data):
        result = re.search(pattern, data)
        require(result, f"{root}: missing {pattern}")
        return result.group(1)
    def seconds(label):
        return float(capture(label+r" completed, taking ([\d.]+)s", sd))
    steps = int(capture(r" steps=(\d+)", job))
    cfg = float(capture(r" cfg=([\d.]+)", job))
    calls = steps * (2 if cfg != 1 else 1)
    npu_vae = " V=1 " in job
    turbo = "turbo=1" in job
    require("model=anima-base-v1.0" in job and f"V={int(npu_vae)} seed=12345" in job
            and f"turbo={int(turbo)}" in job and "size=512x768 sampler=euler" in job, "job")
    if turbo:
        require((steps,cfg)==(4,1) and npu_vae and "turbo_v5" in anim and
                "fused=v5 strength=1.0 scheduler=discrete flow_shift=3" in job, "Turbo settings")
    require("sd-cli rc=0 " in job and "animad rc=0 " in job, "exit codes")
    route = "QNN" if npu_vae else "CPU"
    require(f"TE=CPU DiT=chainrun workers=3 VAE={route}" in anim and "shards=10+10+8" in anim, "route")
    require(anim.count("backend=libQnnHtp.so build=v2.51.0.260929181845 backendCreate rc=0x0 OpPackage=skipped")==3, "HTP")
    require(anim.count("deviceCreate rc=0x0 setPowerConfig rc=0x0 DCVS_V3 MAX rpc=100")==3, "power")
    require(anim.count("backendId=6 socModel=85 graphs=1")==28, "SoC or graph count")
    require(anim.count(" U16 elements=")==140 and anim.count("boundary=ARM")==140, "native boundaries")
    require(len(re.findall(r"worker=\d+ exit rc=0",anim))==3, "worker exit")
    graphs = re.findall(r"graph=blk(\d+) contextCreateFromBinary rc=0x0 graphRetrieve rc=0x0", anim)
    require(list(map(int,graphs)) == list(range(28)), "graph loading order")
    require("qwen3" in sd and "using TAE for encoding / decoding" in sd and "seed 12345" in sd, "TE/VAE/seed")
    raw = re.findall(r"graphExecute block=(\d+) rc=(0x[0-9a-f]+) ms=([\d.]+) arm_in_ms=([\d.]+) arm_out_ms=([\d.]+)", anim)
    require([int(r[0]) for r in raw] == list(range(28))*calls, "missing, duplicated or reordered layers")
    require(all(r[1]=="0x0" for r in raw), "graphExecute")
    timings = np.asarray([r[2:] for r in raw], dtype=float)
    require(np.isfinite(timings).all() and timings[:,0].min()>0, "invalid timers")
    workers = re.findall(r"worker=(\d+) chainrun graphExecute block=(\d+)", anim)
    shards = [sorted({int(i) for p,i in workers if p==pid}) for pid in dict.fromkeys(p for p,i in workers)]
    require(shards==[list(range(10)),list(range(10,20)),list(range(20,28))], "worker split")
    pids = set(pid for pid,_ in workers)
    if npu_vae:
        pids.add(capture(r"worker=(\d+) vaerun backend=libQnnHtp.so .*backendCreate rc=0x0 deviceCreate rc=0x0",anim))
        require("vaerun setPowerConfig rc=0x0 DCVS_V3 MAX rpc=100" in anim
                and "vaerun tensor=z type=U16" in anim and "vaerun tensor=img type=U16" in anim
                and "vaerun graph=vae contextCreateFromBinary rc=0x0 graphRetrieve rc=0x0" in anim
                and anim.count("vaerun graphExecute rc=0x0")==1
                and re.search(r"vaerun pid=\d+ exit rc=0",anim), "NPU VAE")
    trace = (root/"logcat.log").read_text(errors="replace").splitlines()
    scoped = [s for s in trace if (len(s.split())>=6 and s.split()[2] in pids) or "HexAnima:" in s]
    (root/"workers.log").write_text("\n".join(scoped)+"\n",encoding="utf-8")
    cdsp = {s.split()[2] for s in scoped if "libQnnHtpV73Skel.so?qnn_2_51_0_skel_handle_invoke" in s
            and "_dom=cdsp on domain 3" in s}
    require(cdsp==pids, f"missing worker CDSP evidence, found {cdsp} expected {pids}")
    rd = root/"req"/"r0"
    require((rd/"finished").exists() and (rd/"qh.cpu").exists(), "missing handshakes")
    if turbo:
        t = np.linspace(1,.001,4)
        sigmas = np.array([np.fromfile(rd/f"t_{i}.bin","<f4").item() for i in range(4)])
        require(abs(sigmas-3*t/(1+2*t)).max()<2e-7,"flow shift mismatch")
    hashes = []
    for i in range(calls):
        p = rd/f"out_{i}.bin"
        velocity = np.fromfile(p, "<f4")
        require(velocity.size==16*96*64 and np.isfinite(velocity).all() and velocity.any(), str(p))
        hashes.append(digest(p))
    png = root/"result.png"
    with Image.open(png) as im:
        require(im.format=="PNG" and im.size==(512,768), "PNG size")
        pixels = np.asarray(im)
        require(pixels.std()>0, "constant PNG")
        psha = sha256(pixels.tobytes()).hexdigest()
    data = dict(steps=steps, cfg=cfg, seed=12345, calls=calls, graph_executes=len(raw),
                prompt=capture(r"prompt=(.+?) negative=",job), png=digest(png), pixels=psha,
                load_ms=int(capture(r"load_ms=(\d+)", job)),
                te_s=seconds("get_learned_condition"), sampling_s=seconds("sampling"),
                vae_s=seconds("decode_first_stage"),
                htp_s=round(timings[:,0].sum()/1000,6),
                arm_in_s=round(timings[:,1].sum()/1000,6), arm_out_s=round(timings[:,2].sum()/1000,6),
                htp_block_p50_ms=float(np.median(timings[:,0])),
                adapter_s=sum(map(float,re.findall(r"adapter S=\d+ L=\d+ ([\d.]+)s",anim))),
                elapsed_ms=int(capture(r"animad rc=0 .* elapsed_ms=(\d+)",job)),
                all_velocities=sha256("".join(hashes).encode()).hexdigest())
    data["non_htp_s"] = round(data["sampling_s"]-data["htp_s"],6)
    if npu_vae:
        data["vae_htp_ms"]=float(capture(r"vaerun graphExecute rc=0x0 ms=([\d.]+)",anim))
        if "app-run-" in root.name:
            system=(root/"system.log").read_text(encoding="utf-8").replace("\0","")
            uid=capture(r"HexAnima: start .* uid=(\d+)", "\n".join(scoped))
            require(int(uid)>=10000 and "Enforcing" in system,"non-root package")
            proc=dict(re.findall(r"^pid=(\d+)\n(.*?)(?=^pid=|\Z)",system,re.M|re.S))
            expected = pids | {capture(r"animad pid=(\d+)",job),capture(r"sd-cli pid=(\d+)",job)}
            require(set(proc)==expected and len(expected)==6,"incomplete App process snapshot")
            for pid,snapshot in proc.items():
                require(re.search(rf"Uid:\s+{uid}\s",snapshot) and "u:r:untrusted_app_34:" in snapshot,
                        "unexpected domain or uid "+pid)
            data["app_uid"]=int(uid)
    if turbo:
        data["sigmas"]=sigmas.tolist()
    if "overlap=" in job:
        data["overlap"]=int(capture(r"overlap=(\d)",job))
        data["client_start_ms"]=int(capture(r"start_ms=(\d+)",job))
    if "inter-worker=U16" in anim:
        stats = re.findall(r"ctxHits=(\d+) embHit=(\d+) loraHit=(\d+) links=(\d+)",anim)
        require(len(stats)==calls*3, "shared buffer events")
        hits = np.asarray(stats,dtype=int).sum(axis=0).tolist()
        require(hits[-1]==calls*27, "U16 links")
        data.update(zip(("ctx_hits","emb_hits","lora_hits","links"),hits))
    if ref:
        require(digest(ref/"x_0.bin")==digest(rd/"x_0.bin"),"oracle uses different noise")
        require(digest(ref/"t_0.bin")==digest(rd/"t_0.bin"),"oracle uses different sigma")
        r = np.fromfile(ref/"reference_0.raw","<f4").astype(float)
        y = np.fromfile(rd/"out_0.bin","<f4").astype(float)
        data.update(first_velocity_cos=float(y@r/(np.linalg.norm(y)*np.linalg.norm(r))),
                    first_velocity_rel_l2=float(np.linalg.norm(y-r)/np.linalg.norm(r)))
    (root/"report.json").write_text(json.dumps(data,indent=2)+"\n")
    print(root, json.dumps(data,indent=2))
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--ref", type=Path)
    args = ap.parse_args()
    runs = [check(r,args.ref) for r in args.runs]
    for key in ("steps","cfg","seed","prompt","all_velocities","pixels","png"):
        require(len({r[key] for r in runs})==1, f"mismatch: {key}")
    if len(runs)>1:
        print(f"{len(runs)} runs: all velocities, decoded pixels and PNG bytes identical")
