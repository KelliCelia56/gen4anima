"""Stream local model files into the isolated test UID. Never write a Stage D model path."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import time

p=argparse.ArgumentParser()
p.add_argument("serial")
p.add_argument("models",type=Path,help="root with Anima-base-v1.0 and LoRAs")
args=p.parse_args()
adb=["adb","-s",args.serial,"shell","-T"]
pkg="com.hexanima.npu.sm8735"
dst="files/gpu_anima"
assets=[
    ("Anima-base-v1.0/anima-base-v1.0.safetensors","bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e"),
    ("LoRAs/anima_turbo_4step_v5.safetensors","5b9964b41d313ff9c627d7a20df5342bb60b6f049cbcd0267de699884367119c"),
]

def inside(command,**kwargs):
    return subprocess.check_output(adb+[f"run-as {pkg} sh -c '{command}'"],**kwargs).decode().strip()

if subprocess.check_output(adb+["getprop ro.product.device"]).strip()!=b"onyx":
    raise SystemExit("expected onyx")
subprocess.run(adb+["mkdir -p /data/local/tmp/hexanima-sm8735/stage-e"],check=True)
inside(f"umask 077; test -f files/common_v73/.ready && mkdir -p {dst} && chmod 700 {dst}")
for rel,expected in assets:
    src=args.models/rel
    with src.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
            raise ValueError(src)
    name=f"{dst}/{src.name}"
    start=time.monotonic()
    if inside(f"if [ -f {name} ]; then echo existing; fi")!="existing":
        partial=name+".part"
        print("upload",src.name,src.stat().st_size,flush=True)
        # adb shell on Windows can truncate binary stdin at 0x1a. Use sync
        # protocol, then stream a read-only FD into the package under its UID.
        tmp=f"/data/local/tmp/hexanima-sm8735/stage-e/{src.name}.upload"
        subprocess.run(adb[:3]+["push",str(src),tmp],check=True)
        subprocess.run(adb+[f"run-as {pkg} sh -c 'umask 077; cat > {partial}' < {tmp}"],check=True)
        if inside(f"sha256sum {partial}").split()[0]!=expected:
            raise ValueError(partial)
        inside(f"mv {partial} {name}")
        subprocess.run(adb+[f"rm -f {tmp}"],check=True)
    if inside(f"sha256sum {name}").split()[0]!=expected:
        raise ValueError(name)
    print(name,expected,"rc=0 seconds",round(time.monotonic()-start,3),flush=True)
inside(f"umask 077; touch {dst}/.ready && chmod 600 {dst}/.ready")
