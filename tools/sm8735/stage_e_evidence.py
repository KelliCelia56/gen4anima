"""Make a portable, allow-listed Stage E report. No APK, weights, SDK or keys in this ZIP."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work/sm8735/stage-e"
DOC = ROOT / "docs"
IMAGES = DOC / "sm8735/stage-e"
D = DOC / "sm8735/stage-d"
NPU_PNG = "dc22f3522710930cd3e50323f55299377d5e35bf98f664d5f3845a264f9f842c"


def draw(rows):
    # Separate plots. RSS and KGSL overlap in unified memory, never stack them.
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 566" width="1050" height="566">',
           '<title>SM8735 | Turbo v5 | 4 steps | elapsed seconds and peak memory</title>',
           '<rect width="1050" height="566" fill="#f5f7fa" rx="15"/>',
           '<g font-family="Segoe UI, sans-serif" font-size="16" fill="#142b43">']
    def label(x, y, s, size=16, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{s}</text>')
    def bar(x, y, v, maxval, width, color, digits):
        w = v * width / maxval
        svg.append(f'<rect x="{x}" y="{y-11}" width="{w:.1f}" height="12" rx="4" fill="{color}"/>')
        label(int(x+w+7), y, f"{v:.{digits}f}", 14)
    label(25, 36, "SM8735   /   Anima Turbo v5", 22, 650)
    label(300, 36, "Elapsed seconds", 17, 650)
    label(696, 36, "Peak GiB", 17, 650)
    label(790, 36, "RSS (blue)   /   KGSL (orange)", 14)
    scale = max(time for _,time,_,_ in rows)
    mem = max(max(rss,gpu) for _,_,rss,gpu in rows)
    for i,(name,time,rss,gpu) in enumerate(rows):
        y = 81 + 52*i
        label(26, y, name, 16, 550)
        bar(300, y, time, scale, 297, "#158471" if "NPU" in name else "#4944a8", 3)
        bar(696, y-8, rss, mem, 250, "#3570af", 2)
        if gpu:
            bar(696, y+10, gpu, mem, 250, "#d6772f", 2)
    label(25, 545, "RSS and KGSL overlap. NPU RSS sums worker snapshots and excludes DSP allocations. Each row is a single run.", 15)
    svg.append("</g></svg>")
    (IMAGES / "profile.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    for name in ("failed","cli","offline","hd","npu","gpu_app","npu_app","hd_app","regular","regular_app","first_npu"):
        ap.add_argument("--" + name.replace("_", "-"), required=True)
    args = ap.parse_args()
    runs = {}
    for key, dirname in vars(args).items():
        if not re.fullmatch(r"[a-z0-9-]+", dirname):
            raise ValueError(dirname)
        runs[key] = WORK / dirname
    IMAGES.mkdir(parents=True, exist_ok=True)
    for key, name in (("cli","opencl-512"),("hd","opencl-768"),("hd_app","flash-app"),
                      ("regular","regular-768"),("regular_app","regular-app"),
                      ("offline","fused-512"),("failed","partial-840")):
        shutil.copyfile(runs[key] / "result.png", IMAGES / (name + ".png"))
    reports = {}
    keylog = []
    for key, directory in runs.items():
        keylog.append(f"\n=== {key}  {directory.name} ===")
        log = (directory / "job.log").read_text(encoding="utf-8", errors="replace")
        keylog.append(log.rstrip())
        if key == "failed":
            if "job rc=73" not in log:
                raise ValueError("expected native partial coverage")
        else:
            report = json.loads((directory / "report.json").read_text())
            report["run"] = directory.name
            reports[key] = report
            if report["png"] != sha256((directory/"result.png").read_bytes()).hexdigest():
                raise ValueError("unverified PNG")
        if key in ("npu","npu_app","first_npu"):
            if report["png"] != NPU_PNG or report["graph_executes"] != 112:
                raise ValueError("NPU regression")
            rss = [line.split() for line in (directory/"memory.tsv").read_text().splitlines()
                   if line and line[0].isdigit() and len(line.split()) == 4]
            if max(int(s[1]) for s in rss) < 6:
                raise ValueError("missing NPU process samples")
            report["rss_kib"] = max(int(s[2]) for s in rss)
            text = (directory/"animad.log").read_text()
            regex = r"(DiT backend=|backendCreate rc=|graphExecute block=(?:0|27) |vaerun graphExecute)"
        else:
            mem = (directory/"memory.tsv").read_text(encoding="utf-8-sig")
            if (directory/"recheck.log").is_file():
                keylog.append((directory/"recheck.log").read_text(encoding="utf-8-sig"))
            keylog.extend(dict.fromkeys(x for x in mem.splitlines() if x.startswith("# ")))
            text = (directory/"sdcli.log").read_text(encoding="utf-8",errors="replace")
            regex = (r"(default device:|flash attention auto:|E_SETUP|E_RSS|E_COVERAGE|E_APPLIED .*final_layer|"
                     r"have been applied|apply lora at runtime|apply_loras completed|loading tensors completed|"
                     r"get_learned_condition completed|sampling completed|decode_first_stage completed|"
                     r"generate_image completed|processing \d+ tiles|VAE decode tile|E_GRAPH .*max_mnk=(1536|3072),8192|"
                     r"E_GRAPH backend=CPU|taehv compute buffer|anima compute buffer|failed to allocate|ran out of memory|"
                     r"unused lora tensor .*final\.layer|unused lora tensor .*blocks\.0\.adaln\.modulation\.mlp\.1\.)")
        keylog.extend(x for x in text.splitlines() if re.search(regex, x))
        if key != "failed":
            keylog.append(json.dumps(report, ensure_ascii=False))
    for cli,app in (("npu","npu_app"),("cli","gpu_app"),("hd","hd_app"),("regular","regular_app")):
        same = reports[cli]["png"] == reports[app]["png"]
        keylog.append(f"{cli} vs {app} byte_exact={same}")
        print(f"{cli} vs {app} byte_exact={same}")
    apk = WORK / "HexAnima-SM8735.apk"
    keylog.insert(0,"APK SHA-256 " + sha256(apk.read_bytes()).hexdigest())
    (WORK/"key.log").write_text("\n".join(keylog)+"\n", encoding="utf-8")
    (WORK/"metrics.json").write_text(json.dumps(reports,indent=2)+"\n",encoding="utf-8")
    rows = []
    for key, name in (("npu","NPU CLI    512×768"),("npu_app","NPU App   512×768"),
                      ("offline","GPU CLI    512×768   fused"),("cli","GPU CLI    512×768"),
                      ("gpu_app","GPU App   512×768"),("hd","GPU CLI    768×1024   flash"),
                      ("hd_app","GPU App   768×1024   flash"),("regular","GPU CLI    768×1024   regular"),
                      ("regular_app","GPU App   768×1024   regular")):
        r = reports[key]
        t = r["total_s"] if "total_s" in r else r["elapsed_ms"]/1000
        rows.append((name,t,r["rss_kib"]/2**20,r.get("kgsl_kernel_max_bytes",0)/2**30))
    draw(rows)
    files = {}
    def include(p, name):
        if not p.is_file() or p.stat().st_size > 12_000_000 or p.suffix not in (
                ".log", ".txt", ".json", ".md", ".tsv", ".png", ".svg", ".sha256", ".pid", ".exit"):
            raise ValueError(p)
        files[name] = p
    for f in ("key.log", "metrics.json", "clean-vulkan.log", "clean-opencl.log", "termux-index.log", "host-tools.log",
              "tools.log", "prepare.log", "stage.log", "build-vulkan-first.log", "build-vulkan-full.log",
              "build-vulkan.log", "build-opencl-full.log", "build-opencl.log", "fuse.log", "control-upload.log",
              "gate.log", "thermal.log", "quality.log", "app-ui.png", "verified-gpu.log", "verified-npu.log",
              "package.log", "apk.log", "install.log", "packs-before.log", "packs-after.log",
              "hd-diff.log", "cleanup.log", "flash/apk.log", "flash/install.log", "regular/apk.log", "regular/install.log"):
        include(WORK / f, f)
    for label, run in runs.items():
        for name in ("report.json","job.log","args.txt","sdcli.log","memory.tsv","gpu.pid","gpu.exit",
                     "observe.log","result.png","system.log","animad.log","workers.log","driver.log","recheck.log"):
            if (run/name).is_file():
                include(run/name, f"{run.name}/{name}")
        if label in ("cli","hd","offline","failed","gpu_app","hd_app","regular","regular_app"):
            include(run/"logcat.log", f"{run.name}/logcat.log")
    include(DOC / "SM8735_STAGE_E.md","docs/SM8735_STAGE_E.md")
    for p in [D/"turbo-v5.png",D/"turbo-fp32.png"] + [IMAGES / f for f in (
            "profile.svg","opencl-512.png","opencl-768.png","fused-512.png","partial-840.png",
            "flash-app.png","regular-768.png","regular-app.png")]:
        include(p,p.relative_to(ROOT).as_posix())
    out=WORK/"SM8735-Stage-E-evidence.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, src in sorted(files.items()):
            z.write(src, name)
        z.writestr("SHA256SUMS", "".join(f"{sha256(p.read_bytes()).hexdigest()}  {k}\n" for k,p in sorted(files.items())))
    with zipfile.ZipFile(out) as z:
        if z.testzip() or any("\\" in k for k in z.namelist()):
            raise ValueError("archive integrity")
    print(out, out.stat().st_size, sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
