"""Join RSS samples to real native logs, using the phone clock for both."""
import re
from collections import defaultdict
from pathlib import Path
import sys

g = Path(sys.argv[1])
samples = defaultdict(dict)
mapped = {}
for line in (g/"rss.log").read_text().splitlines():
    ts,pid,rss,name=line.split()
    if pid=="qwen_map_kb":
        mapped[ts]=int(rss),int(name)
    else:
        samples[ts][pid]=(name,int(rss))

start = {}
print("request  samples  sum_RSS_peak_KiB  kup_peak_KiB  sdcli_BF16_mapping_KiB  mapped_RSS_peak_KiB")
for line in (g/"service.log").read_text().splitlines():
    found=re.search(r"(\d\d:\d\d:\d\d\.\d+).*HexAnimaF: (RUN id=(\d+)|POST txt2img 200)",line)
    if not found:
        continue
    t,action,rid=found.groups()
    if rid:
        start[rid]=t
        continue
    if not start:
        continue
    rid,a=start.popitem()
    batch=[s for s in samples if a<=s<=t]
    if not batch:
        continue
    peak=max(sum(x[1] for x in samples[s].values()) for s in batch)
    kup=max((rss for s in batch for name,rss in samples[s].values() if name=="libkup.so"),default=0)
    print(rid,len(batch),peak,kup,*[max(mapped.get(s,(0,0))[i] for s in batch) for i in (0,1)])
