"""Make an allowlisted evidence bundle. Never include native code, keys, SDKs or model data."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    args = ap.parse_args()
    args.runs = [p.resolve() for p in args.runs]
    c = args.runs[0].parent
    if any(run.resolve().parent != c for run in args.runs):
        raise ValueError("expected run folders from a single Stage C directory")
    key = []
    for run in args.runs:
        key.append("## " + run.name)
        key.append((run/"job.log").read_text().strip())
        report = json.loads((run/"report.json").read_text())
        key.append(json.dumps(report, ensure_ascii=False))
        seen = set()
        for name,regex in [
            ("workers.log", r"(?:Successfully opened file .*libQnnHtpV73Skel\.so|libQnnHtpV73Skel\.so\?.*domain 3|HexAnima.*(?:uid=|rc=|sha256=))"),
            ("animad.log", r"(?:backend=|deviceCreate|workers=|shards=|graph=blk(?:0|10|20|27) |adapter S=|graphExecute block=(?:0|9|10|19|20|27) |step (?:0|1|38|39) |exit rc=|request r0)"),
            ("sdcli.log", r"(?:loading llm|loading tae|using TAE|qwen3 build|seed 12345|using Euler|condition completed|sampling completed|decode_first_stage completed|^.*saved to)")]:
            for line in (run/name).read_text(errors="replace").splitlines():
                if not re.search(regex,line,re.I):
                    continue
                m = re.search(r"graphExecute block=(\d+)",line)
                if m and m[1] in seen:
                    continue
                if m:
                    seen.add(m[1])
                key.append(line)
        key.append("")
    (c/"key.log").write_text("\n".join(key),encoding="utf-8")
    dst = c/"SM8735-Stage-C-evidence.zip"
    with zipfile.ZipFile(dst,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        def add(path):
            if path.suffix.lower() not in {".log",".csv",".json",".png",".sha256",".txt"}:
                raise ValueError(path)
            z.write(path,path.relative_to(c).as_posix())
        for name in ("key.log","contexts.csv","check-build.log","runtime-size.log","pack.sha256",
                     "verified.log","shards.log","cal.log","odd.log","even.log","te-check.log",
                     "te-ref.log","te-smoke.log","adapter.log","first-velocity.log","check-three.log",
                     "sdfetch.log","sdprepare.log","sd-build.log",
                     "sd-prefix-missing.log","arm-build.log","apk-build.log","jnilibs.log",
                     "vae.log","app-import.log","app-install.log"):
            if (c/name).is_file():
                add(c/name)
        for path in sorted(c.glob("build/blk*/*")):
            if path.name in {"htp.json","commands.log","hashes.sha256","status.log","context.log",
                             "convert.log","quantize.log","calibration.txt"}:
                add(path)
        for path in sorted(c.glob("replay*/*.log"))+sorted(c.glob("blk12-check/*.log")):
            add(path)
        for run in args.runs:
            for name in ("job.log","system.log","sdcli.log","animad.log","workers.log","result.png","report.json"):
                if (run/name).is_file():
                    add(run/name)
        z.write(Path(__file__).resolve().parents[2]/"docs"/"SM8735_STAGE_C.md","SM8735_STAGE_C.md")
    with zipfile.ZipFile(dst) as z:
        if z.testzip():
            raise ValueError("CRC mismatch")
        print(len(z.namelist()),"entries")
    print(dst,dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
