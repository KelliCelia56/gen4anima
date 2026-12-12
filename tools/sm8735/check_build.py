"""Cross-check the compiled native context manifest and logs before running the full model."""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import json
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="work/sm8735/stage-c")
    parser.add_argument("--turbo", action="store_true", help="check all 28 v5 logs and calibration inputs")
    args = parser.parse_args()
    c = args.directory
    hashes = set()
    total = 0
    with (c / "contexts.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["block", "bytes", "sha256", "soc_model", "dsp_arch", "vtcm_mb", "O",
                         "convert_ms","quantize_ms","context_ms","default43_warning","option66_message"])
        for n in range(28):
            name = f"blk{n}"
            path = c / "blocks" / (name + ".bin")
            log = c / "build" / name if n or args.turbo else c.parent / "stage-b" / "repro"
            if args.turbo:
                rows = (log / "calibration.txt").read_text().splitlines()
                if len(rows)!=12 or not all(f"/cal/{n}/cal{i}.raw " in row
                        and row.count(f"/samples/cal{i}/")==3 for i,row in enumerate(rows)):
                    raise ValueError(f"{name} calibration list")
                export = (c/f"export{n}.log").read_text()
                if "matched=1347" not in export or "fused_in_scope=48/48" not in export:
                    raise ValueError(f"{name} LoRA fusion")
                digest = sha256((c/"onnx"/(name+".onnx")).read_bytes()).hexdigest()
                if f"{digest}  {name}.onnx" not in (log/"hashes.sha256").read_text():
                    raise ValueError(f"{name} stale ONNX")
            config = json.loads((log / "htp.json").read_text())
            graph, = config["graphs"]
            target, = config["devices"]
            if (graph["graph_names"],target["soc_model"], target["dsp_arch"], graph["vtcm_mb"], graph["O"]) != ([name],85,"v73",8,3):
                raise ValueError((name,config))
            ctx = (log / "context.log").read_text(errors="replace")
            if "QnnGraph_finalize done. status 0x0" not in ctx or "soc_model, Value: 85" not in ctx:
                raise ValueError(name+" finalization")
            timings = (log / "status.log").read_text()
            stages = []
            for kind in ("convert","quantize","context"):
                rc,ms = re.findall(rf"{kind} rc=(\d+) wall_ms=(\d+)",timings)[-1]
                if rc!="0":
                    raise ValueError((name,kind,rc))
                stages.append(int(ms))
            value = sha256(path.read_bytes()).hexdigest()
            if value in hashes or f"{value}  {path.name}" not in (log/"hashes.sha256").read_text():
                raise ValueError(name+" duplicate or corrupt")
            hashes.add(value)
            total += path.stat().st_size
            writer.writerow([name,path.stat().st_size,value,85,"v73",8,3,*stages,
                             int("default SoC 43" in ctx),int("option 66" in ctx)])
    print(f"graphs={len(hashes)} total_bytes={total} checked config, stage exit codes, finalize and unique digests")


if __name__ == "__main__":
    main()
