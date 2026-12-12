#!/usr/bin/env python3
"""Stage F phone-side checks. Only writes to cwd. No saved session or Tavern settings."""
import argparse
import base64
import concurrent.futures as cf
import hashlib
import http.client
import http.cookies
import json
import os
import pathlib
import struct
import threading
import time
import zlib

V4, LOCAL = "127.0.0.1", "localhost"
BASE_URL = "/sdapi/v1/"
ORIGIN = "http://127.0.0.1:8000"
MODELS = ["anima-2b-turbo-v5 [NPU 512x768]", "anima-2b-base-v1.0 [NPU 512x768]",
          "anima-2b-turbo-v5 [GPU OpenCL]"]
VAES = ["Automatic", "taew2_1-npu-w8a16", "taew2_1-cpu"]
REF = "dc22f3522710930cd3e50323f55299377d5e35bf98f664d5f3845a264f9f842c"
PROMPT = "a red fox sitting under a pine tree, snow, soft sunlight, anime illustration"
REQUEST = dict(prompt=PROMPT, negative_prompt="blurry, low quality, low resolution", width=512, height=768,
               sampler_name="Euler", scheduler="Automatic", steps=20, cfg_scale=7, seed=12345,
               override_settings={"sd_vae": "Automatic"}, alwayson_scripts={"ADetailer": {"args": []}},
               restore_faces=False, enable_hr=False, hr_scale=2, save_images=False, send_images=True,
               do_not_save_samples=True, do_not_save_grid=True)
CORS = {"access-control-allow-origin": "*", "access-control-allow-methods": "GET, POST, OPTIONS",
        "access-control-allow-headers": "Content-Type, Authorization, Cache-Control, Pragma, Accept, Accept-Language, X-Requested-With",
        "access-control-allow-private-network": "true",
        "cross-origin-resource-policy": "cross-origin"}
OUTPUT_LOCK = threading.Lock()


def emit(event, **fields):
    with OUTPUT_LOCK:
        print(json.dumps(dict(ts=time.strftime("%H:%M:%S"), event=event, **fields),
                         ensure_ascii=False, separators=(",", ":")), flush=True)


def call(host, path, payload=None, *, method=None, empty=True, status=200, extra=None, silent=False):
    tavern = path.startswith(("/csrf-token", "/api/sd/"))
    conn = http.client.HTTPConnection(host, 8000 if tavern else 7860, timeout=1900)
    headers = {"Content-Type": "application/json", "Origin": ORIGIN}
    if not tavern and empty:
        headers["Authorization"] = "Basic "
    if extra:
        headers.update(extra)
    method = method or ("POST" if payload is not None else "GET")
    body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    start = time.monotonic()
    try:
        conn.request(method, path, body, headers)
        ip = conn.sock.getpeername()[0]
        response = conn.getresponse()
        data = response.read()
        ms = round(1000 * (time.monotonic() - start), 1)
        metadata = {k.lower(): v for k, v in response.getheaders()}
        if not silent or response.status != status:
            emit("http", host=host, ip=ip, method=method, path=path, status=response.status, ms=ms)
        assert response.status == status, (method, path, response.status)
        if not tavern:
            if method == "OPTIONS":
                assert metadata.get("access-control-max-age") == "600", (path, metadata.get("access-control-max-age"))
                assert "access-control-request-headers" in metadata.get("vary", "").lower(), (path, metadata.get("vary"))
            for k, v in CORS.items():
                if k == "access-control-allow-headers" and extra and "Access-Control-Request-Headers" in extra:
                    got = {h.strip().lower() for h in metadata.get(k, "").split(",") if h.strip()}
                    req = {h.strip().lower() for h in extra["Access-Control-Request-Headers"].split(",") if h.strip()}
                    base = {h.strip().lower() for h in v.split(",") if h.strip()}
                    assert (base | req) <= got, (path, got, req)
                else:
                    assert metadata.get(k) == v, (path, k, metadata.get(k), v)
        if path == "/csrf-token":
            jar = http.cookies.SimpleCookie()
            for name, value in response.getheaders():
                if name.lower() == "set-cookie":
                    jar.load(value)
            cookie = "; ".join(f"{name}={m.coded_value}" for name, m in jar.items())
            assert cookie
            return {"Cookie": cookie, "X-CSRF-Token": json.loads(data)["token"]}
        if not data:
            return None
        try:
            return json.loads(data)
        except ValueError:
            return data.decode()
    finally:
        conn.close()


def api(name, payload=None, host=V4, **kwargs):
    return call(host, BASE_URL + name, payload, **kwargs)


def health(**kwargs):
    return call(V4, "/health", **kwargs)


def idle():
    p = api("progress", silent=True)
    assert p == dict(progress=0, eta_relative=0, current_image=None, textinfo=None,
                     state=dict(skipped=False, interrupted=False, job="", job_count=0, job_no=0,
                                sampling_step=0, sampling_steps=0)), p
    return p


def select(index=0, vae=0, host=V4):
    settings = dict(sd_model_checkpoint=MODELS[index], sd_vae=VAES[vae])
    assert api("options", settings, host, empty=False) == {}
    assert api("options", host=host, empty=False) == settings
    idle()


def smoke():
    for host in [V4, LOCAL, "::1"]:
        pre = call(host, BASE_URL+"txt2img", method="OPTIONS", empty=False, status=204, extra={
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization, cache-control, content-type, pragma",
            "Access-Control-Request-Private-Network": "true"})
        call(host, BASE_URL+"txt2img", method="OPTIONS", empty=False, status=204, extra={
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization, cache-control, content-type, pragma, x-custom-test",
            "Access-Control-Request-Private-Network": "true"})
        names = ("sd-models", "samplers", "schedulers", "sd-vae", "sd-modules", "upscalers",
                 "latent-upscale-modes", "loras")
        with cf.ThreadPoolExecutor(len(names)) as pool:
            a = dict(zip(names, pool.map(lambda n: api(n, host=host), names)))
        assert [m["title"] for m in a["sd-models"]] == MODELS
        for m in a["sd-models"]:
            assert m["model_name"] == m["title"] and len(m["sha256"]) == 64 and m["hash"] and m["filename"]
        assert a["sd-vae"] == a["sd-modules"] == [dict(model_name=n, filename=f) for n, f in
                                                   zip(VAES, ["", "vae.bin", "taew2_1.safetensors"])]
        assert a["samplers"] == [dict(name="Euler", aliases=["euler"], options={})]
        assert a["schedulers"] == [dict(name=s, label=s) for s in ["Automatic", "Discrete"]]
        assert a["upscalers"] == [dict(name="None", model_name=None, model_path=None, model_url=None, scale=1)]
        assert a["latent-upscale-modes"] == []
        assert a["loras"][0]["name"] == a["loras"][0]["alias"] == "anima_turbo_4step_v5" and a["loras"][0]["path"]
        select(1, 2, host)
        select(0, 0, host)
        p = api("progress", host=host)
        assert p == idle()
        emit("direct_contract", host=host, concurrent=len(names), headers=CORS, empty_basic=True, options_no_header=True)
    for key in ("sd_model_checkpoint", "sd_vae"):
        api("options", {key: "unavailable"}, status=400)
    for change in [dict(width=513), dict(prompt=PROMPT+"<lora:unavailable:1.0>"), dict(width=1536, height=1536)]:
        api("txt2img", {**REQUEST, **change}, status=400)
    emit("health", **health())


def check_png(encoded, w, h):
    data = base64.b64decode(encoded, validate=True)
    assert data.startswith(b"\x89PNG\r\n\x1a\n") and struct.unpack(">II", data[16:24]) == (w, h)
    offset = 8
    pixels = bytearray()
    while offset < len(data):
        n, kind = struct.unpack_from(">I4s", data, offset)
        chunk = data[offset+4:offset+8+n]
        assert zlib.crc32(chunk) == struct.unpack_from(">I", data, offset+8+n)[0]
        if kind == b"IDAT":
            pixels.extend(chunk[4:])
        offset += n + 12
    assert offset == len(data) and kind == b"IEND" and len(zlib.decompress(pixels)) >= w*h*3
    return data


def render(label, host=V4, *, changes=None, proxy=None, fixed=True):
    body = {**REQUEST, **(changes or {})}
    start = time.monotonic()
    if proxy:
        r = proxy("generate", body)
    else:
        r = api("txt2img", dict(body, url="http://localhost:7860", auth="ignored-probe-field"), host)
    elapsed = round(1000*(time.monotonic()-start), 1)
    assert len(r["images"]) == 1
    info = json.loads(r["info"])
    assert not ({"auth", "url", "alwayson_scripts"} & (info.keys() | r["parameters"].keys()))
    blob = check_png(r["images"][0], body["width"], body["height"])
    sha = hashlib.sha256(blob).hexdigest()
    pathlib.Path(label+".png").write_bytes(blob)
    keys = ("request_id", "seed", "width", "height", "steps", "cfg_scale", "flow_shift", "backend", "vae_backend",
            "warm", "qwen_cache_hit", "animad_pid", "context_loads", "load_ms", "graph_execute_ok", "vae_execute_ok",
            "opencl_dit", "opencl_tiles", "elapsed_ms")
    emit("png", label=label, http_ms=elapsed, sha256=sha, **{k: info[k] for k in keys})
    assert sha == info["sha256"] and info["prompt"] == body["prompt"]
    if body.get("seed", -1) >= 0:
        assert info["seed"] == body["seed"]
    else:
        assert info["seed"] > 0
    if fixed:
        assert (info["steps"], info["cfg_scale"], info["flow_shift"]) == (4, 1, 3)
        assert info["graph_execute_ok"] == 112 and info["vae_execute_ok"] == 1
        assert sha == REF, sha
    return info


def tracked(*args, **kwargs):
    steps = []
    with cf.ThreadPoolExecutor(1) as pool:
        future = pool.submit(render, *args, **kwargs)
        while not future.done():
            p = api("progress", silent=True)
            s = p["state"]
            if s["job_count"]:
                assert 0 < p["progress"] <= 1 and s["sampling_steps"] > 0
                if not steps or steps[-1] != s["sampling_step"]:
                    steps.append(s["sampling_step"])
                    emit("progress", step=steps[-1], total=s["sampling_steps"], ratio=p["progress"])
            time.sleep(.25 if not kwargs.get("changes") else .55)
        result = future.result()
    idle()
    assert len(steps) >= 2, steps
    return result


def gate():
    select()
    assert health()["resident"]["pid"] == 0
    a = tracked("cold", V4)
    b = tracked("hot", LOCAL)
    assert (a["context_loads"], b["context_loads"]) == (28, 0)
    assert not a["warm"] and b["warm"] and a["animad_pid"] == b["animad_pid"] != 0
    assert health()["resident"]["graphs"] == 224
    emit("gate", pid=a["animad_pid"], matches=REF)


def vary():
    select()
    start = health()["resident"]["pid"]
    assert start
    changed = tracked("new-prompt", changes={"prompt": "an orange cat in a sunlit garden, anime illustration"},
                      fixed=False)
    assert changed["warm"] and changed["animad_pid"] == start and not changed["qwen_cache_hit"]
    assert changed["sha256"] != REF and changed["graph_execute_ok"] == 112
    again = tracked("original-prompt")
    assert again["warm"] and not again["qwen_cache_hit"]



def proxy_api(host):
    session = call(V4, "/csrf-token")
    url = "http://" + host + ":7860"
    emit("tavern_session", target=url, csrf_cookie=True)

    def post(endpoint, params=None):
        # Tavern debug-logs its generate body. Supply no credentials here.
        return call(V4, "/api/sd/" + endpoint, dict(params or {}, url=url), extra=session)
    return post


def proxy():
    for host in [V4, LOCAL]:
        post = proxy_api(host)
        assert post("ping") == "OK"
        assert post("models") == [dict(value=name, text=name) for name in MODELS]
        assert post("samplers") == ["Euler"]
        assert post("vaes") == VAES
        assert post("schedulers") == ["Automatic", "Discrete"]
        assert post("upscalers") == ["None"]
        assert post("get-model") == MODELS[0]
        for model in [MODELS[1], MODELS[0]]:
            assert post("set-model", {"model": model}) == "OK"
            assert post("get-model") == model
            idle()
        assert health()["resident"]["pid"] == 0
        info = tracked("proxy-" + host, proxy=post)
        assert info["context_loads"] == 28
        emit("proxy_contract", target=host, endpoints=9, status=200)


def background():
    select(1)
    select()
    assert health()["resident"]["pid"] == 0
    start = time.monotonic()
    emit("quiet_start")
    time.sleep(25)
    emit("quiet_end", elapsed=round(time.monotonic()-start, 2))
    a = tracked("background-proxy", proxy=proxy_api(V4))
    b = tracked("background-direct")
    assert a["context_loads"] == 28 and b["context_loads"] == 0
    assert a["animad_pid"] == b["animad_pid"] != 0 and b["warm"]
    emit("background_pass", pid=b["animad_pid"])


def wait_for(predicate, timeout=22):
    end = time.monotonic()+timeout
    while time.monotonic()<end:
        value = predicate()
        if value:
            return value
        time.sleep(.1)
    raise AssertionError("Timeout")


def robust():
    select()
    with cf.ThreadPoolExecutor(2) as pool:
        first = pool.submit(render, "random", changes={"seed": -1}, fixed=False)
        wait_for(lambda: health(silent=True)["current_id"])
        second = pool.submit(render, "fifo")
        wait_for(lambda: health(silent=True)["queue"] == 1)
        emit("queued", **health())
        a = first.result()
        b = second.result()
        assert a["request_id"]+1 == b["request_id"] and a["animad_pid"] == b["animad_pid"]
        assert a["sha256"] != b["sha256"]
        interrupted = pool.submit(api, "txt2img", REQUEST, status=409)
        wait_for(lambda: api("progress", silent=True)["state"]["sampling_step"] >= 1)
        before = health()
        assert api("interrupt", {}) == {}
        assert interrupted.result()["detail"] == "Interrupted"
    idle()
    new = health()
    assert new["resident"]["pid"] == new["queue"] == 0
    emit("interrupted", old_pid=before["resident"]["pid"], **new)
    recovered = tracked("recovered")
    assert not recovered["warm"] and recovered["animad_pid"] != before["resident"]["pid"]


def gpu():
    select()
    if not health()["resident"]["pid"]:
        tracked("before-gpu")
    emit("before_gpu", **health())
    g = tracked("square", changes={"height": 512}, fixed=False)
    assert g["backend"] == g["vae_backend"] == "gpu_opencl" and g["opencl_dit"] == 4 and g["opencl_tiles"] > 0
    assert g["animad_pid"] == 0 and health()["resident"]["pid"] == 0
    select(2)
    emit("selected_gpu", **health())
    g = tracked("explicit-opencl", fixed=False)
    assert g["backend"] == "gpu_opencl" and g["opencl_dit"] == 4 and g["opencl_tiles"] > 0
    select()
    npu = tracked("back-npu")
    assert not npu["warm"] and npu["context_loads"] == 28


def short():
    h = health()
    assert not h["turbo_lock"] and not h["gpu_fallback"] and h["idle_seconds"] == 8
    api("txt2img", dict(REQUEST, height=512), status=400)
    result = tracked("unlock", changes={"steps": 2, "cfg_scale": 1.25, "seed": 0}, fixed=False)
    assert result["steps"] == 2 and result["cfg_scale"] == 1.25 and result["graph_execute_ok"] == 112
    start = time.monotonic()
    wait_for(lambda: not health(silent=True)["resident"]["pid"], 16)
    emit("idle_unloaded", waited_s=round(time.monotonic()-start, 2))


def resume():
    """Observe the normal timeout without changing options, then run a fresh job."""
    h = health()
    assert h["idle_seconds"] == 300 and h["status"] == "idle" and h["resident"]["serving"]
    assert h["sd_model_checkpoint"] == MODELS[0] and h["gpu_fallback"] and h["turbo_lock"]
    emit("resident_start", **h)
    start = time.monotonic()
    while True:
        current = health(silent=True)
        assert current["status"] == "idle" and time.monotonic()-start < 320
        if not current["resident"]["pid"]:
            break
        time.sleep(1)
    elapsed = h["resident"]["idle_ms"]/1000 + time.monotonic()-start
    emit("normal_unload", idle_s=round(elapsed, 2), **current)
    assert 299 <= elapsed < 310
    result = tracked("resume")
    assert not result["warm"] and result["animad_pid"] != h["resident"]["pid"]


def direct_browser_headers():
    """Verify exact st-chatu8 browser-direct getDirectHeaders2 + string-typed fields."""
    select()
    headers = {
        "Accept": "*/*",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }
    payload = {
        **REQUEST,
        "width": "512",
        "height": "768",
        "steps": "4",
        "cfg_scale": "1",
        "seed": -1,
        "override_settings": {"CLIP_stop_at_last_layers": 2, "sd_vae": "Automatic"},
    }
    r = call(LOCAL, BASE_URL + "txt2img", payload, extra=headers)
    assert len(r["images"]) == 1
    info = json.loads(r["info"])
    blob = check_png(r["images"][0], 512, 768)
    assert info["seed"] > 0 and info["graph_execute_ok"] == 112 and info["vae_execute_ok"] == 1
    emit("direct_browser_headers", sha256=hashlib.sha256(blob).hexdigest(), seed=info["seed"],
         elapsed_ms=info["elapsed_ms"], warm=info["warm"])


def main():
    tests = (smoke, gate, vary, proxy, background, robust, gpu, short, resume, direct_browser_headers)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=[t.__name__ for t in tests])
    args = parser.parse_args()
    next(t for t in tests if t.__name__ == args.test)()
    emit("PASS", test=args.test)


if __name__ == "__main__":
    main()
