package com.hexanima.npu;

import android.graphics.*;
import android.util.Base64;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.TimeUnit;
import java.util.regex.*;
import org.json.*;
import static com.hexanima.npu.StageFModels.*;
import static com.hexanima.npu.StageFNative.*;

// Only called from the inference FIFO. kup owns a separate HTP session and
// never touches the DiT process group, even if its own request is cancelled.
final class StageFUpscale {
    static final String X2="Real-ESRGAN anime x2 [NPU]", X4="Real-ESRGAN anime x4 [NPU]";
    static JSONArray names() throws JSONException {
        JSONArray a=new JSONArray();
        for (int s:new int[]{1,2,4}) a.put(new JSONObject().put("name",s==1?"None":s==2?X2:X4)
                .put("scale",s).put("model_name",s==1?JSONObject.NULL:"RealESRGAN_x4plus_anime_6B")
                .put("model_path",JSONObject.NULL).put("model_url",JSONObject.NULL));
        return a;
    }
    static double scale(JSONObject o,boolean extra,boolean auto) throws Failure {
        if (!extra && !o.optBoolean("enable_hr",false)) return auto?2:1;
        String name=o.optString(extra?"upscaler_1":"hr_upscaler","None");
        boolean x4=X4.equals(name),x2=X2.equals(name);
        if (extra) check(x2 || x4,"Select an installed NPU upscaler");
        double s=number(o,extra?"upscaling_resize":"hr_scale",x4?4:x2?2:1);
        if (!extra && !x2 && !x4 && s<1.5) return auto?2:1;
        if (s==1 && (x2||x4)) s=x4?4:2;
        check(s>1 && s<=4,"Upscale factor must be >1 and <=4");
        return s;
    }
    static byte[] decode(String image) throws Failure {
        if (image.startsWith("data:image/")) image=image.substring(image.indexOf(',')+1);
        try { return Base64.decode(image,Base64.DEFAULT); }
        catch (IllegalArgumentException ex) { throw new Failure(400,"Invalid base64"); }
    }
    private static void toRgb(Bitmap b,File file) throws IOException {
        int w=b.getWidth();
        int[] line=new int[w]; byte[] rgb=new byte[3*w];
        try (OutputStream out=new BufferedOutputStream(new FileOutputStream(file))) {
            for (int y=0;y<b.getHeight();y++) {
                b.getPixels(line,0,w,0,y,w,1);
                int i=0;
                for (int c:line) {rgb[i++]=(byte)(c>>16);rgb[i++]=(byte)(c>>8);rgb[i++]=(byte)c;}
                out.write(rgb);
            }
        } finally { b.recycle(); }
    }
    private static byte[] fromRgb(File file,int w,int h,int tw,int th) throws IOException {
        if (file.length()!=3L*w*h) throw new IOException("Incomplete RGB output");
        int[] row=new int[w]; byte[] rgb=new byte[3*w];
        Bitmap b=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888);
        try (DataInputStream in=new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            for (int y=0;y<h;y++) {
                in.readFully(rgb);
                for (int x=0,i=0;x<w;x++) row[x]=0xff000000|((rgb[i++]&255)<<16)|((rgb[i++]&255)<<8)|(rgb[i++]&255);
                b.setPixels(row,0,w,0,y,w,1);
            }
            if (tw!=w || th!=h) {
                Bitmap resized=Bitmap.createScaledBitmap(b,tw,th,true);
                b.recycle(); b=resized;
            }
            ByteArrayOutputStream out=new ByteArrayOutputStream();
            if (!b.compress(Bitmap.CompressFormat.PNG,100,out)) throw new IOException("PNG");
            return out.toByteArray();
        } finally { b.recycle(); }
    }
    static Output run(StageFNative r,Job j,Output src,double scale) throws Exception {
        long begin=now();
        guard(j);
        File model=new File(r.models.files,"upscale_v73/kup_anime_v73_t128.bin");
        if (!new File(model.getParentFile(),".ready").isFile() || !model.isFile())
            throw new Failure(503,"Install the verified upscale_v73 pack");
        BitmapFactory.Options opt=new BitmapFactory.Options();
        opt.inJustDecodeBounds=true;
        BitmapFactory.decodeByteArray(src.png,0,src.png.length,opt);
        int w=opt.outWidth,h=opt.outHeight, times=scale<=2?2:4;
        check(w>=16 && h>=16 && w<=2048 && h<=2048 && (long)w*h<=1572864 && (long)w*h*times*times<=12582912,
              "Unsupported image size (max 1.5 MP input, 12 MP output)");
        int tw=(int)Math.round(scale*w),th=(int)Math.round(scale*h);
        j.backend="qnn_w8a16_sr";
        File dir=new File(r.home,"kup-"+j.id);
        Process p=null;
        try {
            mkdir(dir);
            Bitmap img=BitmapFactory.decodeByteArray(src.png,0,src.png.length);
            check(img!=null,"Invalid image");
            toRgb(img,new File(dir,"in.rgb"));
            guard(j);
            p=r.builder(dir,Arrays.asList(r.bin+"/libkup.so","libQnnHtp.so","libQnnSystem.so",model.getPath())).start();
            int[] tiles={0};
            Pattern ok=Pattern.compile("kup graphExecute_ok=([0-9]+) rc=0x0 .*");
            Thread read=drain(pipe(p),s->{
                Matcher match=ok.matcher(s);
                if (match.matches()) tiles[0]=Integer.parseInt(match.group(1));
                if (s.startsWith("kup ") || s.startsWith("execute error")) log(s);
            });
            try (OutputStream os=p.getOutputStream()) {
                os.write(("run in.rgb "+w+" "+h+" out.rgb "+(times==2?1:0)+"\nquit\n").getBytes(StandardCharsets.US_ASCII));
            }
            while (!p.waitFor(50,TimeUnit.MILLISECONDS)) guard(j);
            read.join(2000);
            if (p.exitValue()!=0 || tiles[0]<=0) throw new Failure(500,"kup failed rc="+p.exitValue());
            guard(j);
            byte[] png=fromRgb(new File(dir,"out.rgb"),w*times,h*times,tw,th);
            guard(j);
            JSONObject info=src.info;
            if (info.has("elapsed_ms")) info.put("base_elapsed_ms",info.getLong("elapsed_ms"));
            info.put("sha256",sha(png)).put("width",tw).put("height",th).put("upscale_graphs",tiles[0])
                .put("upscaler",times==2?X2:X4).put("upscale_ms",now()-begin).put("elapsed_ms",now()-j.start);
            log("SR id="+j.id+" "+tw+"x"+th+" upscale_ms="+info.getLong("upscale_ms")+" total_ms="+info.getLong("elapsed_ms"));
            return new Output(png,info);
        } finally {
            if (p!=null && p.isAlive()) p.destroyForcibly().waitFor();
            clean(dir);
        }
    }
}
