package com.hexanima.npu;

import java.io.File;
import java.security.SecureRandom;
import java.util.Locale;
import java.util.regex.*;
import org.json.*;

final class StageFModels {
    static final String TURBO="anima-2b-turbo-v5 [NPU 512x768]";
    static final String BASE="anima-2b-base-v1.0 [NPU 512x768]";
    static final String GPU="anima-2b-turbo-v5 [GPU OpenCL]";
    static final String AUTO="Automatic", CPU="taew2_1-cpu", HTP="taew2_1-npu-w8a16";
    static final String V5="anima_turbo_4step_v5", DM="anima-base-v1.0.safetensors";
    static final String FOX="a red fox sitting under a pine tree, snow, soft sunlight, anime illustration";
    static final String NEG="blurry, low quality, low resolution";
    static final Pattern TAG=Pattern.compile("(?i)<lora:([a-z0-9_.-]+):([+-]?[0-9.]+)>");
    static final SecureRandom RANDOM=new SecureRandom();
    final File files, common, gpu, turbo, decoder;
    volatile String model=TURBO, vae=AUTO;

    static final class Failure extends Exception {
        final int status;
        Failure(int status,String why) { super(why); this.status=status; }
    }
    static void check(boolean ok,String why) throws Failure { if (!ok) throw new Failure(400,why); }
    StageFModels(File files) {
        this.files=files;
        common=new File(files,"common_v73");
        gpu=new File(files,"gpu_anima");
        turbo=new File(files,"turbo_v5");
        decoder=new File(files,"decoder_v73/vae.bin");
        if (!ready(TURBO)) model=ready(BASE)?BASE:ready(GPU)?GPU:"";
    }
    // The pack installer writes .ready only after SHA-256 verification.
    boolean ready(String name) {
        if (!new File(common,".ready").isFile()
                || new File(common,"qwen_3_06b_base.safetensors").length()!=1192135096L
                || new File(common,"taew2_1.safetensors").length()!=22642902L) return false;
        if (GPU.equals(name)) return new File(gpu,".ready").isFile()
                && new File(gpu,DM).length()==4182218328L
                && new File(gpu,V5+".safetensors").length()==1287698730L;
        if (!TURBO.equals(name) && !BASE.equals(name)) return false;
        File pack=TURBO.equals(name)?turbo:common;
        if (!new File(pack,".ready").isFile() || new File(pack,"small.bin").length()!=306579835L
                || new File(common,"anima.hdr").length()==0 || decoder.length()!=8916992L) return false;
        for (int i=0;i<28;i++) if (new File(pack,"blk"+i+".bin").length()==0) return false;
        return true;
    }
    JSONArray catalog() throws JSONException {
        JSONArray result=new JSONArray();
        for (String s:new String[]{TURBO,BASE,GPU}) if (ready(s)) {
            String path=s.equals(TURBO)?"turbo_v5/small.bin":s.equals(BASE)?"common_v73/small.bin":"gpu_anima/"+DM;
            String sha=s.equals(TURBO)?"985fb9196e26bd2ce25022c25e7dd3f762c7f2fc4d86f39c0c0b69cc05808804"
                :s.equals(BASE)?"6838e9010118a83b151f6c640bb8b5cfdefcc517cc7c7b1a861a494fa645b649"
                :"bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e";
            result.put(new JSONObject().put("title",s).put("model_name",s).put("hash",sha.substring(0,10))
                       .put("sha256",sha).put("filename",path));
        }
        return result;
    }
    JSONArray loras() throws JSONException {
        JSONArray a=new JSONArray();
        File[] entries=gpu.listFiles();
        if (entries!=null && ready(GPU)) for (File f:entries) {
            // Only the verified v5 file has known key coverage and strength.
            if (f.getName().equals(V5+".safetensors")) a.put(new JSONObject().put("name",V5)
                    .put("alias",V5).put("path","gpu_anima/"+f.getName()));
        }
        return a;
    }
    void validate(String which,String v) throws Failure {
        check(ready(which),"Unknown or incomplete checkpoint");
        check(AUTO.equals(v)||CPU.equals(v)||HTP.equals(v),"Unknown VAE");
        check(!GPU.equals(which)||!HTP.equals(v),"Select Automatic or CPU VAE for OpenCL");
    }
    JSONObject options() throws JSONException {
        return new JSONObject().put("sd_model_checkpoint",model).put("sd_vae",vae);
    }
    static String optText(JSONObject j,String key,String fallback) {
        if (j==null || j.isNull(key)) return fallback;
        String v=j.optString(key,"").trim();
        return v.isEmpty()?fallback:v;
    }
    static double number(JSONObject j,String key,double fallback) throws Failure {
        if (j.isNull(key) || "".equals(j.opt(key))) return fallback;
        double n=j.optDouble(key,Double.NaN);
        check(Double.isFinite(n),"Invalid "+key);
        return n;
    }
    static long integer(JSONObject j,String key,long fallback) throws Failure {
        double n=number(j,key,fallback);
        check(n==Math.rint(n) && Math.abs(n)<=9007199254740991L,"Expected integer "+key);
        return (long)n;
    }
    static final class Job {
        String title,vae,backend,prompt,negative;
        boolean opencl,turbo,cpu,locked,cpuTe;
        int w,h,steps,calls;
        long seed;
        float cfg,shift;
        volatile int step;
        volatile boolean cancelled;
        long id,start;
        JSONObject params() throws JSONException {
            return new JSONObject().put("prompt",prompt).put("negative_prompt",negative)
                .put("steps",steps).put("cfg_scale",cfg).put("seed",seed).put("width",w).put("height",h)
                .put("sampler_name","Euler").put("scheduler","Discrete").put("flow_shift",shift)
                .put("sd_model_checkpoint",title).put("sd_vae",vae);
        }
    }
    Job parse(JSONObject body,boolean lock,boolean fallback) throws Exception {
        JSONObject o=body.optJSONObject("override_settings");
        if (o==null) o=new JSONObject();
        Job j=new Job();
        j.title=optText(o,"sd_model_checkpoint",model);
        j.vae=optText(o,"sd_vae",vae);
        if (j.vae.isEmpty() || j.vae.equalsIgnoreCase("Automatic") || j.vae.equalsIgnoreCase("None")) j.vae=AUTO;
        validate(j.title,j.vae);
        j.prompt=body.optString("prompt","").trim();
        j.negative=body.optString("negative_prompt","");
        check(j.prompt.length()<=8192 && j.negative.length()<=8192 &&
                j.prompt.indexOf(0)<0 && j.negative.indexOf(0)<0,"Invalid prompt or length >8192");
        j.opencl=GPU.equals(j.title);
        j.turbo=!BASE.equals(j.title);
        Matcher tags=TAG.matcher(j.prompt);
        int count=0;
        while (tags.find()) {
            check(tags.group(1).equals(V5) && tags.group(2).matches("1(?:\\.0+)?") && ++count==1,
                    "Only verified anima_turbo_4step_v5 at strength 1.0 is installed");
            if (!j.turbo) { j.opencl=true; j.turbo=true; }
        }
        j.prompt=tags.replaceAll("").trim();
        check(!j.prompt.isEmpty() && !(j.prompt+" "+j.negative).toLowerCase(Locale.ROOT).contains("<lora"),
                "Empty prompt or unsupported LoRA tag");
        long w=integer(body,"width",512),h=integer(body,"height",768);
        check(w>=256 && h>=256 && w<=1536 && h<=1536 && (w|h)%16==0 && w*h<=786432,
                "Expected multiples of 16, sides 256..1536 and at most 786432 pixels");
        j.w=(int)w; j.h=(int)h;
        if (w!=512 || h!=768) j.opencl=true;
        if (j.opencl) {
            check(GPU.equals(j.title)||fallback,"NPU requires 512x768 and embedded weights. Enable GPU fallback");
            check(ready(GPU),"Missing verified gpu_anima pack");
            check(!HTP.equals(j.vae),"NPU VAE requires 512x768 NPU. Select Automatic");
        }
        j.backend=j.opencl?"gpu_opencl":"qnn_w8a16";
        j.cpu=CPU.equals(j.vae);
        j.cpuTe=body.optBoolean("cpu_te",false);
        j.seed=integer(body,"seed",-1);
        if (j.seed<0) j.seed=1L+RANDOM.nextInt(Integer.MAX_VALUE);
        String sampler=optText(body,"sampler_name","Euler"), schedule=optText(body,"scheduler",AUTO);
        check("Euler".equalsIgnoreCase(sampler) || sampler.isEmpty(),"Only Euler is installed");
        check(AUTO.equalsIgnoreCase(schedule)||"Discrete".equalsIgnoreCase(schedule)||schedule.isEmpty(),
                "Use Automatic or Discrete scheduler");
        j.locked=lock && j.turbo;
        long steps=j.locked?4:integer(body,"steps",j.turbo?4:20);
        j.cfg=j.locked?1:(float)number(body,"cfg_scale",j.turbo?1:3.5);
        j.shift=j.locked?3:(float)number(body,"flow_shift",3);
        check(steps>=1 && steps<=100 && j.cfg>=1 && j.cfg<=30 && j.shift>=0.1 && j.shift<=30,
                "Expected 1..100 steps, CFG 1..30, flow_shift 0.1..30");
        j.steps=(int)steps; j.calls=j.cfg==1?1:2;
        return j;
    }
}
