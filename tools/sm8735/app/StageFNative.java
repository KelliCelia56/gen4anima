package com.hexanima.npu;

import android.content.Context;
import android.os.SystemClock;
import android.system.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.*;
import java.util.concurrent.TimeUnit;
import java.util.regex.*;
import org.json.*;
import static com.hexanima.npu.StageFModels.*;

// All lifecycle changes run on the single inference executor. Only metrics
// and cancellation flags cross the HTTP, UI and pipe-reader threads.
final class StageFNative {
    final File bin,home,root,cache;
    final StageFModels models;
    volatile Daemon daemon;
    volatile long lastUse;
    private int draining;
    static long now() { return SystemClock.elapsedRealtime(); }
    static void log(String s) { StageFService.record(s); }
    static void mkdir(File dir) throws IOException {
        if (!dir.mkdirs() && !dir.isDirectory()) throw new IOException("mkdir");
    }
    static void clean(File f) throws IOException {
        if (f.isDirectory() && !Files.isSymbolicLink(f.toPath())) {
            File[] files=f.listFiles();
            if (files!=null) for (File child:files) clean(child);
        }
        Files.deleteIfExists(f.toPath());
    }
    StageFNative(Context c, StageFModels models) {
        this.models=models;
        bin=new File(c.getApplicationInfo().nativeLibraryDir);
        home=new File(c.getFilesDir(),"api-work");
        root=new File(home,"req");
        cache=new File(c.getCacheDir(),"stage-f/OpenCL");
    }
    static final class Daemon {
        final String title;
        final boolean cpu;
        final long started=now();
        Process process;
        Thread reader;
        int pid;
        volatile int loads,graphs,vaes,exits;
        volatile long loadMs;
        volatile boolean serving;
        boolean fast;
        volatile long teMs,adapterMs;
        volatile String te;
        static final Pattern WORKER=Pattern.compile("terun backend=(cpu_[a-z0-9_]+) S=([0-9]+) ms=([0-9.]+) rc=0");
        static final Pattern ADAPTER=Pattern.compile("animad: adapter S=[0-9]+ L=[0-9]+ ([0-9.]+)s");
        final Map<String,byte[]> hidden=new LinkedHashMap<String,byte[]>(16,.75f,true) {
            protected boolean removeEldestEntry(Map.Entry<String,byte[]> e) {return size()>16;}
        };
        Daemon(Job j) { title=j.title; cpu=j.cpu; }
        boolean matches(String model,boolean cpu) {
            return title.equals(model) && this.cpu==cpu && process!=null && process.isAlive();
        }
        void accept(String s) {
            if (s.contains("terun backend=")) {
                Matcher m=WORKER.matcher(s);
                if (m.find()) { te=m.group(1); teMs=Math.round(Double.parseDouble(m.group(3))); log(m.group()); }
            } else if (s.matches("animad: worker=[0-9]+ terun Q8_0 i8mm CPU threads=[0-9]+ loaded_ms=[0-9.]+")) {
                log(s);
            } else if (s.startsWith("animad: adapter ")) {
                Matcher m=ADAPTER.matcher(s);
                if (m.matches()) { adapterMs+=Math.round(1000*Double.parseDouble(m.group(1))); log(s); }
            }
            if (s.contains("chainrun graph=blk") && s.contains("contextCreateFromBinary rc=0x0 graphRetrieve rc=0x0")) loads++;
            if (s.contains("chainrun graphExecute block=") && s.contains(" rc=0x0 ")) graphs++;
            if (s.contains("vaerun graphExecute rc=0x0 ")) vaes++;
            if (s.startsWith("animad: serving ")) {
                loadMs=now()-started;
                serving=true;
                log("READY pid="+pid+" contextCreateFromBinary_ok="+loads+" load_ms="+loadMs+" vae="+(cpu?"CPU":"QNN"));
            }
            if (s.matches("animad: (worker=|vaerun pid=|terun pid=)\\d+ exit rc=\\d+")) {
                exits++; log(s);
            }
        }
    }
    static final class Trace {
        final Job j;
        long conditionMs;
        int gpuCalls,split,tiles,phase,finalLayer;
        boolean coverage,bad;
        final String shape;
        final Pattern timing=Pattern.compile("(get_learned_condition|sampling|decode_first_stage) completed, taking ([0-9.]+)s");
        Trace(Job j) { this.j=j; shape="max_mnk="+(j.w*j.h/256)+",8192,2048"; }
        void accept(String line) {
            Matcher m=timing.matcher(line);
            if (m.find()) {
                if (m.group(1).equals("get_learned_condition")) { phase=1; conditionMs=Math.round(Double.parseDouble(m.group(2))*1000); }
                if (m.group(1).equals("sampling")) phase=2;
                log("id="+j.id+" "+m.group(1)+"_s="+m.group(2));
            }
            if (!j.opencl) return;
            if (line.contains("E_COVERAGE total=1347 used=1347 skipped=0 multiplier=1")) coverage=true;
            if (line.contains("E_APPLIED ") && line.contains(".final_layer.linear.weight.")) finalLayer++;
            if (phase==0 || !line.contains("E_GRAPH backend=")) return;
            if (!line.contains("E_GRAPH backend=OpenCL ")) { bad=true; return; }
            if (phase==1 && line.contains(shape)) {
                if (line.contains("matmul=52 ")) { if (++split==28) { gpuCalls++; split=0; } }
                else gpuCalls++;
                j.step=Math.min(j.steps,gpuCalls/j.calls);
            }
            if (phase==2 && !line.contains(" matmul=0 ")) tiles++;
        }
        void verify() throws Failure {
            if (!j.opencl) return;
            log("id="+j.id+" E_GRAPH OpenCL="+gpuCalls+" "+shape+" vae_tiles="+tiles+
                    " v5_1347="+coverage+" final_layer="+finalLayer+" bad="+bad);
            if (bad || split!=0 || gpuCalls!=j.steps*j.calls || (!j.cpu && tiles==0)
                    || (j.turbo && (!coverage || finalLayer!=3))) throw new Failure(500,"OpenCL dispatch or LoRA coverage failed");
        }
    }
    interface Sink { void accept(String s); }
    static Thread drain(BufferedReader in,Sink sink) {
        Thread t=new Thread(()->{
            try (BufferedReader r=in) {
                for (String s;(s=r.readLine())!=null;) sink.accept(s);
            } catch (IOException ignored) {}
        },"anima-trace");
        t.start();
        return t;
    }
    static BufferedReader pipe(Process p) {
        return new BufferedReader(new InputStreamReader(p.getInputStream(),StandardCharsets.UTF_8));
    }
    ProcessBuilder builder(File dir,List<String> argv) {
        ProcessBuilder b=new ProcessBuilder(argv).directory(dir).redirectErrorStream(true);
        Map<String,String> e=b.environment();
        e.put("LD_LIBRARY_PATH",bin+":/system/lib64:/vendor/lib64");
        e.put("HOME",dir.getPath()); e.put("TMPDIR",dir.getPath());
        e.put("ADSP_LIBRARY_PATH",bin.getPath());
        return b;
    }
    void launch(Job j) throws Exception {
        clean(home); mkdir(root);
        File dm=new File(home,DM);
        Files.copy(new File(models.common,"anima.hdr").toPath(),dm.toPath());
        try (RandomAccessFile sparse=new RandomAccessFile(dm,"rw")) { sparse.setLength(4182218328L); }
        File pack=j.turbo?models.turbo:models.common;
        // No user values in shell code. A dedicated group lets cancellation
        // terminate only this daemon and its private workers during blocking IPC.
        ProcessBuilder b=builder(home,Arrays.asList("/system/bin/setsid","/system/bin/sh","-c",
                "echo $$; exec \"$@\"","anima",bin+"/libanimad.so",pack+"/small.bin","--serve",root.getPath()));
        Map<String,String> e=b.environment();
        for (String k:new String[]{"ANIMAD_NOHMX","ANIMAD_NOGROUPS","ANIMAD_NOMLOCK","ANIMA_NOPREVIEW",
                                    "CHAINRUN_TRACE","CHAINRUN_REQUIRE_BURST"}) e.put(k,"1");
        e.put("ANIMA_BACKEND","qnn_w8a16"); e.put("ANIMA_TRANSPORT","shared");
        File te=new File(models.files,"te_v73");
        boolean fast=new File(te,".ready").isFile() && new File(te,"te_embed.f16").length()==311164928
                && new File(te,"bf16.offsets").isFile() && new File(te,"qwen3-encoder-q8_0.gguf").length()==468207776;
        if (fast) {
            e.put("ANIMAD_TE_DIR",te.getPath()); e.put("ANIMAD_TE_Q8","1"); e.put("ANIMAD_TE_SM","512");
            e.put("ANIMAD_TE_BF16",models.common+"/qwen_3_06b_base.safetensors");
            e.put("ANIMAD_FAST_ADAPTER","1");
        } else e.put("ANIMA_CPU_LLM",models.common+"/qwen_3_06b_base.safetensors");
        e.put("ANIMAD_HOME",home.getPath()); e.put("ANIMAD_BIN",bin.getPath());
        e.put("ANIMAD_CHAIN_DIR",pack.getPath());
        if (j.cpu) e.put("ANIMAD_CPU_VAE","1"); else e.put("ANIMAD_VAE_BIN",models.decoder.getPath());
        Daemon d=new Daemon(j); d.fast=fast;
        d.process=b.start(); daemon=d;
        d.process.getOutputStream().close();
        BufferedReader in=pipe(d.process);
        d.pid=Integer.parseInt(in.readLine());
        if (d.pid<=1) throw new IOException("invalid group");
        d.reader=drain(in,d::accept);
        log("LOAD pid="+d.pid+" animad --serve "+j.title);
    }
    static boolean groupAlive(int pid) throws ErrnoException {
        if (pid<=1) return false;
        try { Os.kill(-pid,0); return true; }
        catch (ErrnoException ex) { if (ex.errno==OsConstants.ESRCH) return false; throw ex; }
    }
    void ensureReleased() throws Exception {
        if (draining==0) return;
        long limit=now()+5000;
        while (groupAlive(draining)) {
            if (now()>limit) throw new Failure(503,"Previous NPU process group still draining");
            Thread.sleep(25);
        }
        draining=0;
    }
    void unload(String reason,boolean force) throws Exception {
        Daemon d=daemon;
        if (d==null) { ensureReleased(); return; }
        long begin=now();
        Process p=d.process;
        if (!force && p.isAlive()) {
            new File(root,"quit").createNewFile();
            force=!p.waitFor(8,TimeUnit.SECONDS);
        }
        if (force && p.isAlive()) {
            if (d.pid>1 && groupAlive(d.pid)) Os.kill(-d.pid,OsConstants.SIGTERM); else p.destroy();
            if (!p.waitFor(3,TimeUnit.SECONDS)) {
                if (d.pid>1 && groupAlive(d.pid)) Os.kill(-d.pid,OsConstants.SIGKILL);
                p.destroyForcibly().waitFor();
            }
        }
        if (d.reader!=null) d.reader.join(1500);
        draining=d.pid; daemon=null;
        ensureReleased();
        clean(home);
        log("UNLOAD reason="+reason+" pid="+d.pid+" rc="+p.exitValue()+" exits="+d.exits+
                " group_empty=true elapsed_ms="+(now()-begin));
    }
    void select(String model,String vae) throws Exception {
        models.validate(model,vae);
        if (daemon!=null && !daemon.matches(model,CPU.equals(vae))) unload("options",false);
        models.model=model; models.vae=vae;
        log("SELECT "+model+" vae="+vae);
    }
    JSONObject resident(boolean busy) throws JSONException {
        Daemon d=daemon;
        return new JSONObject().put("pid",d!=null?d.pid:0).put("model",d==null?"":d.title)
                .put("serving",d!=null && d.serving && d.process.isAlive()).put("contexts",d==null?0:d.loads)
                .put("graphs",d==null?0:d.graphs).put("idle_ms",d==null || busy?0:Math.max(0,now()-lastUse));
    }

    ProcessBuilder client(Job j,File dir,boolean external,byte[] hidden) throws Exception {
        File g=models.gpu, s=models.common;
        String prompt=j.prompt+(j.opencl && j.turbo?"<lora:"+V5+":1.0>":"");
        List<String> args=new ArrayList<>(Arrays.asList(bin+(j.opencl?"/libsdcli_gpu.so":"/libsdcli.so"),
                "--diffusion-model",(j.opencl?g:home)+"/"+DM,"--llm",s+"/qwen_3_06b_base.safetensors",
                "--taesd",s+"/taew2_1.safetensors","--mmap"));
        if (j.opencl) Collections.addAll(args,"--type","f16","--backend",
                "te=cpu,diffusion=GPUOpenCL,vae="+(j.cpu?"cpu":"GPUOpenCL"),
                "--auto-fit","off","--flash-attn",j.w*j.h>512*768?"on,diffusion=off":"auto",
                "--vae-tiling","--vae-tile-size","256x384","--lora-model-dir",g.getPath(),
                "--lora-apply-mode","at_runtime","--verbose");
        Collections.addAll(args,"-t",external?"6":"4","-W",""+j.w,"-H",""+j.h,"--sampling-method","euler",
                "--cfg-scale",""+j.cfg,"--steps",""+j.steps,"--scheduler","discrete","--flow-shift",""+j.shift,
                "-p",prompt,"-n",j.negative,"-s",""+j.seed,"-o",dir+"/result.png");
        ProcessBuilder b=builder(dir,args);
        Map<String,String> e=b.environment();
        if (j.opencl) {
            mkdir(cache); e.put("ANIMA_GPU_TRACE","1");
            e.put("XDG_CACHE_HOME",cache.getParent()); e.put("GGML_OPENCL_KERNEL_CACHE_DIR",cache.getPath());
        } else {
            e.put("SD_NPU_MODE","extern"); e.put("SD_NPU_DIR",dir.getPath());
            // Never reuse a conditional-only .done for the unconditional half of CFG.
            e.put("SD_TE_DIR",dir.getPath()); e.put("SD_TE_MODE",hidden!=null||external?"extern":"dump");
            if (!external) new File(dir,"cpu-te").createNewFile();
            if (hidden!=null) {
                Files.write(new File(dir,"qh.bin").toPath(),hidden);
                new File(dir,"qh.bin.done").createNewFile();
            }
            if (!j.cpu) {
                mkdir(new File(dir,"vae"));
                e.put("SD_VAE_MODE","extern"); e.put("SD_VAE_DIR",dir+"/vae");
            }
        }
        return b;
    }
    static String sha(byte[] bytes) throws Exception {
        StringBuilder s=new StringBuilder();
        for (byte b:MessageDigest.getInstance("SHA-256").digest(bytes)) s.append(String.format(Locale.ROOT,"%02x",b&255));
        return s.toString();
    }
    static void guard(Job j) throws Failure {
        if (j.cancelled) throw new Failure(409,"Interrupted");
        if (now()-j.start>1800000) throw new Failure(504,"Generation timeout");
    }
    static final class Output {
        final byte[] png; final JSONObject info;
        Output(byte[] png,JSONObject info) { this.png=png; this.info=info; }
    }
    Output generate(Job j) throws Exception {
        Process cli=null;
        File dir=null;
        boolean success=false;
        try {
            guard(j);
            ensureReleased();
            if (daemon!=null && (j.opencl || !daemon.matches(j.title,j.cpu)))
                unload(j.opencl?"gpu":"variant",false);
            guard(j);
            boolean warm=daemon!=null;
            if (!j.opencl && !warm) launch(j);
            Daemon d=daemon;
            int startGraphs=warm?d.graphs:0, startVae=warm?d.vaes:0;
            boolean external=d!=null && d.fast && !j.cpuTe && j.calls==1;
            String key=(external?"mixed:":"legacy:")+j.prompt;
            byte[] hidden=warm && j.calls==1?d.hidden.get(key):null;
            boolean hit=hidden!=null;
            if (d!=null) { d.teMs=0; d.adapterMs=0; d.te=null; }
            dir=new File(j.opencl?home:root,"r"+j.id);
            mkdir(dir);
            ProcessBuilder b=client(j,dir,external,hidden);
            guard(j);
            if (!j.opencl) {
                File tmp=new File(dir,"job");
                Files.write(tmp.toPath(),(j.steps+" "+j.calls+"\n").getBytes(StandardCharsets.US_ASCII));
                Os.rename(tmp.getPath(),dir+"/start");
            }
            log("RUN id="+j.id+" backend="+j.backend+" "+j.w+"x"+j.h+" steps="+j.steps+" cfg="+j.cfg+
                    " warm="+warm+" qwen_hit="+hit+" pid="+(d==null?0:d.pid));
            Trace trace=new Trace(j);
            cli=b.start();
            cli.getOutputStream().close();
            Thread read=drain(pipe(cli),trace::accept);
            while (!cli.waitFor(60,TimeUnit.MILLISECONDS)) {
                guard(j);
                if (d!=null) {
                    if (!d.process.isAlive()) throw new Failure(500,"animad exited rc="+d.process.exitValue());
                    j.step=Math.min(j.steps,(d.graphs-startGraphs)/(28*j.calls));
                }
            }
            read.join(2000);
            guard(j);
            if (cli.exitValue()!=0) throw new Failure(500,"sd-cli exited rc="+cli.exitValue());
            trace.verify();
            int graphs=0,loads=0,vaes=0;
            if (d!=null) {
                File finish=new File(dir,"finished");
                long until=now()+2000;
                while (now()<until && (!finish.exists() || d.graphs-startGraphs<j.steps*j.calls*28)) Thread.sleep(10);
                graphs=d.graphs-startGraphs; vaes=d.vaes-startVae; loads=warm?0:d.loads;
                if (!d.serving || !d.process.isAlive() || d.loads!=28 || !finish.isFile()
                        || graphs!=j.steps*j.calls*28 || vaes!=(j.cpu?0:1))
                    throw new Failure(500,"Incomplete HTP execution data");
                if (!hit && j.calls==1) {
                    File state=new File(dir,external?"qh.bin":"qh_ref.bin");
                    long len=state.length();
                    if (len>0 && len<=512*4096 && len==new File(dir,"qids.bin").length()*1024)
                        d.hidden.put(key,Files.readAllBytes(state.toPath()));
                }
            }
            guard(j);
            byte[] png=Files.readAllBytes(new File(dir,"result.png").toPath());
            java.nio.ByteBuffer header=java.nio.ByteBuffer.wrap(png);
            if (png.length<24 || header.getLong(0)!=0x89504e470d0a1a0aL || header.getInt(16)!=j.w || header.getInt(20)!=j.h)
                throw new Failure(500,"Invalid PNG");
            String hash=sha(png);
            long elapsed=now()-j.start;
            String vae=j.cpu?"cpu":j.opencl?"gpu_opencl":"qnn_w8a16";
            JSONObject info=j.params().put("backend",j.backend).put("vae_backend",vae).put("elapsed_ms",elapsed)
                    .put("request_id",j.id).put("warm",warm).put("qwen_cache_hit",hit).put("turbo_locked",j.locked)
                    .put("animad_pid",d==null?0:d.pid).put("context_loads",loads).put("load_ms",loads==0?0:d.loadMs)
                    .put("graph_execute_ok",graphs).put("vae_execute_ok",vaes).put("opencl_dit",trace.gpuCalls)
                    .put("opencl_tiles",trace.tiles).put("sha256",hash)
                    .put("te_backend",hit?"lru":d!=null && d.te!=null?d.te:"cpu_sd")
                    .put("tokens",new File(dir,"qids.bin").length()/4)
                    .put("te_ms",hit?0:d!=null && d.te!=null?d.teMs:trace.conditionMs)
                    .put("condition_ms",trace.conditionMs).put("adapter_ms",d==null?0:d.adapterMs);
            log("DONE id="+j.id+" rc=0 ms="+elapsed+" contexts="+loads+" graphExecute_ok="+graphs+
                " vae="+vae+" png="+hash);
            success=true;
            return new Output(png,info);
        } finally {
            if (cli!=null && cli.isAlive()) {
                cli.destroy();
                if (!cli.waitFor(2,TimeUnit.SECONDS)) cli.destroyForcibly().waitFor();
            }
            if (!success) unload(j.cancelled?"interrupt":"failed",true);
            if (dir!=null) {
                Files.deleteIfExists(new File(dir,"start").toPath());
                clean(dir);
            }
            lastUse=now();
        }
    }
}
