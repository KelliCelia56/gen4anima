"""Run in the private ADB staging tree on the phone. No chat or stored settings access."""
import base64
import hashlib
import json
from pathlib import Path
import time
import sys

from stage_g_prompts import prompts
from test_stage_f_api import api, call, health, proxy_api, check_png, emit, REQUEST, REF, V4, LOCAL

X2 = "Real-ESRGAN anime x2 [NPU]"
X4 = "Real-ESRGAN anime x4 [NPU]"
HEAD = {"Cache-Control": "no-cache", "Pragma": "no-cache"}
BENCH = prompts()

def run(label, prompt="fox", *, proxy=None, size=(512,768), **params):
    req = {**REQUEST, "prompt":BENCH[prompt], **params}
    t = time.monotonic()
    res = proxy("generate",req) if proxy else api("txt2img",req,extra=HEAD)
    elapsed = round(1000*(time.monotonic()-t),1)
    data = check_png(res["images"][0],*size)
    Path(label+".png").write_bytes(data)
    info = json.loads(res["info"])
    assert info["prompt"] == req["prompt"]
    assert (info["width"],info["height"]) == size
    assert hashlib.sha256(data).hexdigest() == info["sha256"]
    assert info["graph_execute_ok"] == 112 and info["vae_execute_ok"] == 1
    assert info["backend"] == info["vae_backend"] == "qnn_w8a16"
    keep = ("request_id","width","height","warm","qwen_cache_hit","animad_pid","context_loads","load_ms",
            "graph_execute_ok","vae_execute_ok","tokens","te_backend","te_ms","condition_ms","adapter_ms",
            "base_elapsed_ms","upscale_ms","upscale_graphs","upscaler","elapsed_ms","sha256")
    emit("result",label=label,http_ms=elapsed,**{k:info[k] for k in keep if k in info})
    if size != (512,768):
        assert info["upscale_graphs"]==35 and info["upscaler"]==(X4 if size[0]>1024 else X2)
    return info, elapsed, res["images"][0]

def test():
    api("txt2img",method="OPTIONS",status=204,extra={"Access-Control-Request-Method":"POST",
        "Access-Control-Request-Headers":"authorization,cache-control,content-type,pragma"})
    assert [item["name"] for item in api("upscalers",host=LOCAL,extra=HEAD)] == ["None",X2,X4]
    assert health()["service_wake"] and not health()["default_hr"]
    first, _, _ = run("warmup","alt")
    pid = first["animad_pid"]
    def same(*args, **kwargs):
        m = run(*args, **kwargs)
        assert m[0]["animad_pid"]==pid and m[0]["warm"] and m[0]["context_loads"]==0
        return m
    short, a, encoded = same("short")
    long, b, _ = same("long","long")
    assert not short["qwen_cache_hit"] and not long["qwen_cache_hit"] and long["tokens"]>=300
    assert short["te_backend"]=="cpu_bf16_neon" and long["te_backend"]=="cpu_q8_0"
    again, c, _ = same("lru")
    assert again["qwen_cache_hit"] and short["sha256"]==again["sha256"]
    cpu, _, _ = same("legacy",cpu_te=True)
    assert cpu["sha256"]==REF and cpu["te_backend"]=="cpu_sd"
    x2,d,_=same("x2",size=(1024,1536),enable_hr=True,hr_upscaler=X2,hr_scale=2)
    same("x4",size=(2048,3072),enable_hr=True,hr_upscaler=X4,hr_scale=4)
    same("custom",size=(768,1152),enable_hr=True,hr_scale=1.5)
    r=api("extra-single-image",dict(image=encoded,upscaler_1=X2,upscaling_resize=2),extra=HEAD)
    extra=check_png(r["image"],1024,1536)
    assert hashlib.sha256(extra).hexdigest()==x2["sha256"]
    emit("extra",**json.loads(r["html_info"]))
    api("extra-single-image",dict(image="bad",upscaler_1=X4),status=400)
    for host in (V4,LOCAL):
        post=proxy_api(host)
        assert post("ping")=="OK"
        names=post("upscalers")
        emit("proxy",host=host,upscalers=names)
        assert X2 in names and X4 in names
    st, _, _=same("tavern",proxy=post)
    assert st["qwen_cache_hit"] and st["sha256"]==short["sha256"]
    assert health()["resident"]["pid"]==pid
    emit("gates",short_ms=a,long_ms=b,lru_ms=c,x2_ms=d)
    assert a<10000 and b<=12000 and d<=14000
    emit("PASS",pid=pid)

def isolated():
    """Exercise HTTP without clicking a plugin or changing settings or model selection."""
    state = health()
    assert state["status"] == "idle" and not state["queue"] and state["service_wake"]
    assert state["backend"] == "qnn_w8a16" and state["turbo_lock"]
    size = (1024,1536) if state["default_hr"] else (512,768)
    api("txt2img", method="OPTIONS", status=204, extra={
        "Access-Control-Request-Method":"POST",
        "Access-Control-Request-Headers":"authorization,cache-control,content-type,pragma"})
    assert [x["name"] for x in api("upscalers",host=LOCAL,extra=HEAD)] == ["None",X2,X4]
    post = proxy_api(LOCAL)
    assert post("ping") == "OK" and X2 in post("upscalers")
    short, _, _ = run("isolated-direct", size=size)
    long, ms, _ = run("isolated-long", "long", size=size)
    repeat, _, _ = run("isolated-proxy", proxy=post, size=size)
    assert long["tokens"] >= 300 and repeat["qwen_cache_hit"]
    assert long["context_loads"] == repeat["context_loads"] == 0
    assert short["animad_pid"] == long["animad_pid"] == repeat["animad_pid"]
    assert short["sha256"] == repeat["sha256"]
    final = health()
    assert final["resident"]["pid"] == short["animad_pid"]
    for key in ("sd_model_checkpoint","sd_vae","turbo_lock","default_hr","service_wake"):
        assert final[key] == state[key]
    emit("PASS",default_hr=state["default_hr"],long_http_ms=ms,proxy_matches_direct=True)

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="isolated":
        isolated()
    elif len(sys.argv)>1 and sys.argv[1]=="reference":
        data=Path("legacy.png").read_bytes()
        assert hashlib.sha256(data).hexdigest()==REF
        pid=health()["resident"]["pid"]
        for s, model in ((2,X2),(4,X4)):
            r=api("extra-single-image",dict(image=base64.b64encode(data).decode(),upscaler_1=model,upscaling_resize=s),extra=HEAD)
            Path(f"legacy-x{s}.png").write_bytes(check_png(r["image"],512*s,768*s))
            emit("reference",**json.loads(r["html_info"]))
        if pid:
            assert health()["resident"]["pid"]==pid
    elif len(sys.argv)>1 and sys.argv[1]=="overflow":
        # Token boundary probe only, kept separate from the quality/latency samples.
        BENCH["overflow"]="a red fox under a pine tree,"+" watercolor,"*169
        info,_,_=run("overflow","overflow")
        assert info["tokens"]>512 and info["te_backend"]=="cpu_sd" and not info["qwen_cache_hit"]
        emit("PASS",tokens=info["tokens"])
    elif len(sys.argv)>1 and sys.argv[1]=="long-hr":
        warm,_,_=run("warm-hr","alt")
        new,ms,_=run("long-hr","long",size=(1024,1536),enable_hr=True,hr_scale=2,hr_upscaler=X2)
        assert new["tokens"]>=300 and not new["qwen_cache_hit"] and new["context_loads"]==0
        hit,_,_=run("after-hr","alt")
        assert hit["animad_pid"]==warm["animad_pid"]==new["animad_pid"]
        assert hit["context_loads"]==0 and hit["qwen_cache_hit"] and hit["sha256"]==warm["sha256"]
        assert ms<=14000
        emit("PASS",long_hr_ms=ms)
    elif len(sys.argv)>1 and sys.argv[1]=="auto":
        assert health()["default_hr"]
        run("default-x2",size=(1024,1536))
    else:
        test()
