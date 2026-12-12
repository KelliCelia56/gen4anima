"""Build Stage D's allowlisted, model-free log bundle after validating the runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import zipfile
import numpy as np
from PIL import Image
from check_stage_c import digest, require


def compare(a,b):
    with Image.open(a) as im:
        x = np.asarray(im.convert("RGB"),dtype=float)
    with Image.open(b) as im:
        y = np.asarray(im.convert("RGB"),dtype=float)
    e = x-y
    return dict(psnr_db=float(10*np.log10(255**2/np.mean(e*e))) if e.any() else None,
                mae=float(np.mean(abs(e))), maxabs=int(abs(e).max()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("runs",nargs="+",help="run directory names under stage-d")
    parser.add_argument("--models",type=Path,help="also compare actual Turbo latent decoding with TAEW FP32")
    args = parser.parse_args()
    d = args.folder.resolve()
    c = d.parent/"stage-c"
    z = d/"d3"
    repo = Path(__file__).resolve().parents[2]
    baseline = c/"app-run-1797050765684"
    original = json.loads((baseline/"report.json").read_text())
    keys = []
    reports = {}
    runs = []
    for name in args.runs:
        require(re.fullmatch(r"d[123]-(?:base-)?(?:cli-[a-f0-9]+|app-run-\d+)",name),name)
        run = d/name
        info = json.loads((run/"report.json").read_text())
        require(info["png"]==digest(run/"result.png"),"stale report "+name)
        require(info["prompt"]==original["prompt"] and info["seed"]==12345, "prompt or seed")
        require(info["graph_executes"]==info["calls"]*28,"incomplete graph count")
        is_app = "app-run-" in name
        if is_app:
            require(info["app_uid"]>0, "app UID")
        job = (run/"job.log").read_text().strip()
        if info["steps"]==20:
            require(info["cfg"]==3.5 and info["all_velocities"]==original["all_velocities"], "Base regression")
            if " V=0 " in job:
                require(info["png"]==original["png"], "CPU VAE regression")
                group = "cpu"
            else:
                group = "base"
        else:
            require(info["steps"]==4 and info["cfg"]==1 and " V=1 " in job and "turbo=1" in job,"v5 settings")
            group = "turbo"
        reports.setdefault(group,[]).append((name,info))
        runs.append(run)
        keys.extend(["",f"## {name}",job,json.dumps(info,ensure_ascii=False)])
        lines = (run/"animad.log").read_text().splitlines()
        for line in lines:
            if re.search(r"shared mapping|backendCreate|setPowerConfig|graph=blk(?:0|27) |"
                         r"chain ready|DiT backend=|vaerun |exit rc=|adapter S=",line):
                keys.append(line)
        calls = [line for line in lines if "graphExecute block=" in line]
        keys.extend([calls[0],calls[-1]])
        for line in (run/"workers.log").read_text(errors="replace").splitlines():
            if ("_dom=cdsp on domain 3" in line and "qnn_2_51_0_skel_handle_invoke" in line) or "HexAnima:" in line:
                keys.append(line)
    for group in ("cpu","base","turbo"):
        for key in ("png","pixels","all_velocities"):
            require(len({info[key] for _,info in reports[group]})==1, group+" mismatch "+key)
    require(sum(n.startswith("d3-cli-") for n,_ in reports["turbo"])>=2 and
            any(n.startswith("d3-app-run-") for n,_ in reports["turbo"]), "CLI or App missing")
    for group in ("base","turbo"):
        first = d/reports[group][0][0]
        for name,info in reports[group][1:]:
            for p in ["result.png",*(f"req/r0/out_{i}.bin" for i in range(info["calls"]))]:
                require((first/p).read_bytes()==(d/name/p).read_bytes(),f"{name} byte mismatch {p}")
    base = next(d/n for n,_ in reports["base"] if n.startswith("d2-app-run-"))
    turbo = next(d/n for n,_ in reports["turbo"] if n.startswith("d3-app-run-"))
    metrics = dict(base_vs_c=compare(base/"result.png",baseline/"result.png"),
                   turbo_vs_fp32=compare(turbo/"result.png",z/"ref0.png"))
    # Only the first step has identical inputs. Later differences measure trajectory drift.
    rd = turbo/"req/r0"
    s = reports["turbo"][0][1]["sigmas"]+[0.0]
    state = np.fromfile(z/"x_0.bin","<f4")
    trajectory = []
    for i in range(4):
        ref = np.fromfile(z/f"reference_{i}.raw","<f4")
        state = state + ref*np.float32(s[i+1]-s[i])
        got = np.fromfile(rd/(f"x_{i+1}.bin" if i<3 else "vae/z.bin"),"<f4")
        trajectory.append(float(np.linalg.norm((got-state).astype(float))/np.linalg.norm(state.astype(float))))
    require(np.allclose(state,np.fromfile(z/"z0.raw","<f4"),atol=1e-6),"Euler replay mismatch")
    metrics["turbo_post_step_latent_rel_l2"] = trajectory
    for key,run in (("base",base),("turbo",turbo)):
        rd=run/"req/r0/vae"
        latent=np.fromfile(rd/"z.bin","<f4")
        cpu=np.fromfile(d/"d1/fox/z.bin" if key=="base" else z/"z0.raw","<f4")
        metrics[key+"_latent_rel_l2"]=float(np.linalg.norm((latent-cpu).astype(float))/np.linalg.norm(cpu.astype(float)))
    if args.models:
        os.environ["MODELS"]=str(args.models.resolve())
        sys.path.insert(0,str(repo/"export"))
        import torch
        import taehv_torch as vae
        from check_vae_d import scores
        torch.set_num_threads(5)
        rd=turbo/"req/r0/vae"
        with torch.inference_mode():
            latent=torch.from_numpy(np.fromfile(rd/"z.bin","<f4").reshape(1,16,96,64))
            cpu=vae.decode(vae.load(),latent).numpy().reshape(-1)
        actual=np.fromfile(rd/"vae_out.bin","<f4")
        psnr,mae,mx=scores(actual,cpu)
        print("same-latent Turbo decoder",psnr,mae,mx)
        require(psnr>=32,"Turbo decoder regression")
        metrics["turbo_decoder_vs_torch"]=dict(psnr_db=float(psnr),mae=float(mae),maxabs=float(mx))
    for stage in ("d2","d3"):
        apk = d/stage/"HexAnima-SM8735.apk"
        with zipfile.ZipFile(apk) as f:
            entries=f.namelist()
            libs=[n for n in entries if n.endswith(".so")]
            require(len(libs)==9 and all(re.fullmatch(r"lib/arm64-v8a/[^/]+\.so",p) for p in libs)
                    and not any("\\" in p for p in entries), "bad zip layout")
            for lib in libs:
                require(hashlib.sha256(f.read(lib)).hexdigest()==digest(apk.parent/"jnilibs"/lib),lib)
        metrics[stage+"_apk_sha256"]=digest(apk)
    (d/"comparison.json").write_text(json.dumps(metrics,indent=2)+"\n")
    keys.append(json.dumps(metrics,indent=2))
    (d/"key.log").write_text("\n".join(keys)+"\n",encoding="utf-8")
    print(json.dumps(metrics,indent=2))

    dst = d/"SM8735-Stage-D-evidence.zip"
    with zipfile.ZipFile(dst,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        def add(path, arcname=None):
            require(path.suffix.lower() in {".log",".csv",".json",".png",".sha256",".txt",".md"},str(path))
            require(path.is_file() and not path.is_symlink(),str(path))
            bundle.write(path,arcname or path.relative_to(d).as_posix())
        for name in ("comparison.json","key.log","build-sd.log"):
            add(d/name)
        for name in ("accuracy.log","export.log","status.log","capture.log","vae1.log","vae2.log",
                     "commands.log","calibration.txt","hashes.sha256","htp.json"):
            add(d/"d1"/name)
        for subject in ("fox","city","boat","flower"):
            for name in ("result.png","npu.png","sdcli.log"):
                add(d/"d1"/subject/name)
        for name in ("neon.log","enc.txt","check.log","cpu-vae.log"):
            add(d/"d2"/name)
        for stage in ("d2","d3"):
            for name in ("apk-build.log","app-install.log","import.log"):
                add(d/stage/name)
        for name in ("download.log","test-lora.log","ref0.log","ref123.log","ref0.png","ref1.png","ref2.png",
                     "extract.log","small-check.log","ort-all.log","test0.log","overlap.log","base-recheck.log",
                     "check-build.log","contexts.csv","base-verified.log","turbo_v5.sha256","verified.log"):
            add(z/name)
        for path in sorted(z.glob("samples/*/input.json")):
            add(path)
        for path in sorted(z.glob("blocks/test.*/*")):
            if path.name in {"binaries.sha256","hashes.sha256","main.log","reload.log","status.log","delta.log"}:
                add(path)
        for j in range(28):
            add(z/f"export{j}.log")
            for name in ("status.log","calibration.txt","commands.log","hashes.sha256","htp.json","context.log"):
                add(z/"build"/f"blk{j}"/name)
        for run in runs:
            for n in ("job.log","system.log","sdcli.log","animad.log","workers.log","result.png","report.json"):
                add(run/n)
        for n in ("job.log","animad.log","sdcli.log","result.png","report.json"):
            add(baseline/n,"stage-c/"+n)
        add(repo/"docs/SM8735_STAGE_D.md","SM8735_STAGE_D.md")
        for path in sorted((repo/"docs/sm8735/stage-d").glob("*.png")):
            add(path,"sm8735/stage-d/"+path.name)
    with zipfile.ZipFile(dst) as f:
        require(not f.testzip() and len(set(f.namelist()))==len(f.namelist()), "bad archive")
        print("files",len(f.namelist()),"bytes",dst.stat().st_size,"sha256",digest(dst))


if __name__=="__main__":
    main()
