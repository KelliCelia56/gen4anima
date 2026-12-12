package com.hexanima.npu;

import android.app.*;
import android.content.Intent;
import android.os.*;
import android.util.Log;
import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;
import org.json.*;
import static com.hexanima.npu.StageFModels.*;
import static com.hexanima.npu.StageFNative.now;

public final class StageFService extends Service {
    static final String STOP="stop",LOCAL="local",CANCEL="cancel";
    static final String CHANNEL="anima-f";
    static volatile StageFService live;
    static volatile String message="未启动";
    static volatile long preview;
    static final Deque<String> history=new ArrayDeque<>();
    static synchronized void record(String s) {
        Log.i("HexAnimaF",s);
        if (history.size()>=64) history.removeFirst();
        history.addLast(String.format(Locale.ROOT,"%tT  %s",new Date(),s));
    }
    static synchronized String recent() {
        StringBuilder b=new StringBuilder();
        Iterator<String> it=history.descendingIterator();
        for (int i=0;i<9 && it.hasNext();i++) b.append(it.next()).append('\n');
        return b.toString();
    }
    final ThreadPoolExecutor work=new ThreadPoolExecutor(1,1,0,TimeUnit.SECONDS,
            new ArrayBlockingQueue<>(4),r->new Thread(r,"anima-fifo"));
    final ScheduledExecutorService timer=Executors.newSingleThreadScheduledExecutor();
    final Handler main=new Handler(Looper.getMainLooper());
    final Object jobs=new Object();
    StageFModels models;
    StageFNative runner;
    StageFHttp http;
    volatile Job current;
    volatile boolean stopping,online;
    boolean lock,fallback,lan;
    int port,idle;
    long sequence;
    PowerManager.WakeLock wake;
    String lastNotice="";
    public IBinder onBind(Intent i) { return null; }
    public void onCreate() {
        super.onCreate();
        getSystemService(NotificationManager.class).createNotificationChannel(
                new NotificationChannel(CHANNEL,"Anima 推理服务",NotificationManager.IMPORTANCE_LOW));
        wake=getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"HexAnima:generate");
        wake.setReferenceCounted(false);
        models=new StageFModels(getFilesDir());
        runner=new StageFNative(this,models);
    }
    Notification notice(String detail) {
        int flags=PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT;
        PendingIntent ui=PendingIntent.getActivity(this,1,new Intent(this,StageFActivity.class),flags);
        PendingIntent stop=PendingIntent.getService(this,2,new Intent(this,StageFService.class).setAction(STOP),flags);
        return new Notification.Builder(this,CHANNEL).setSmallIcon(android.R.drawable.ic_menu_gallery)
                .setOngoing(true).setOnlyAlertOnce(true).setContentIntent(ui)
                .setContentTitle("HexAnima  ·  "+address()).setContentText(detail)
                .setStyle(new Notification.BigTextStyle().bigText(detail))
                .addAction(new Notification.Action.Builder(null,"停止服务",stop).build()).build();
    }
    String address() { return online?String.join("  ",http.bound):"本机生成"; }
    String detail() {
        Job j=current;
        StageFNative.Daemon d=runner.daemon;
        String status=j!=null?"生图中  "+j.step+"/"+j.steps+"  "+j.backend:
                stopping?"正在关闭":"空闲";
        return status+" · "+(j!=null?j.title:d==null?models.model+" · 未加载":d.title+(d.serving?" · 常驻":" · 加载中"));
    }
    void refresh() {
        if (stopping || live!=this) return;
        String s=detail();
        if (!s.equals(lastNotice)) {
            getSystemService(NotificationManager.class).notify(7860,notice(s));
            lastNotice=s;
        }
    }
    public int onStartCommand(Intent intent,int flags,int id) {
        String action=intent==null?STOP:intent.getAction();
        if (STOP.equals(action)) { shutdown(); return START_NOT_STICKY; }
        if (CANCEL.equals(action)) { cancel(); if (live==null) stopSelf(); return START_NOT_STICKY; }
        if (stopping) return START_NOT_STICKY;
        boolean local=LOCAL.equals(action);
        if (live==null) {
            live=this;
            port=intent.getIntExtra("port",7860);
            idle=intent.getIntExtra("idle",300);
            lock=intent.getBooleanExtra("lock",true);
            fallback=intent.getBooleanExtra("fallback",true);
            lan=intent.getBooleanExtra("lan",false);
            startForeground(7860,notice("正在启动"));
            if (!local) {
                try {
                    if (port<1024 || port>65535 || port==8000 || idle<5 || idle>86400)
                        throw new IllegalArgumentException();
                    http=new StageFHttp(this,intent.getStringExtra("credentials"));
                    http.listen();
                    online=true;
                    message="API 已开启";
                    record("LISTEN "+address()+" idle_s="+idle+" lock="+lock+" fallback="+fallback+
                            " uid="+android.os.Process.myUid());
                } catch (Exception e) {
                    message="监听失败，检查端口或认证格式 · "+e.getClass().getSimpleName();
                    record(message); shutdown(); return START_NOT_STICKY;
                }
            }
            timer.scheduleAtFixedRate(()->{
                main.post(this::refresh);
                if (current==null && runner.daemon!=null && now()-runner.lastUse>=idle*1000L && work.getQueue().isEmpty()) {
                    try {
                        work.execute(()->{
                            if (runner.daemon!=null && now()-runner.lastUse>=idle*1000L) {
                                try { runner.unload("idle",false); }
                                catch (Exception e) { record("idle drain "+e.getClass().getSimpleName()); }
                            }
                        });
                    } catch (RejectedExecutionException ignored) {}
                }
            },1,1,TimeUnit.SECONDS);
        }
        if (local) {
            String input=intent.getStringExtra("job");
            new Thread(()->{
                try {
                    JSONObject body=new JSONObject(input);
                    StageFNative.Output out=generate(body);
                    File file=new File(getFilesDir(),"local-f.png");
                    Files.write(file.toPath(),out.png);
                    preview=now(); message="已生成 · "+out.info.getLong("elapsed_ms")+" ms";
                } catch (Failure e) { message=e.getMessage(); record("LOCAL "+message); }
                catch (Exception e) { message="本机生成失败"; record("LOCAL "+e.getClass().getSimpleName()); }
                finally { if (!online) main.post(this::shutdown); }
            },"anima-local").start();
        }
        refresh();
        return START_NOT_STICKY;
    }
    <T> T serial(Callable<T> task) throws Exception {
        if (stopping) throw new Failure(503,"Service stopping");
        try {
            return work.submit(()->{
                if (stopping) throw new Failure(503,"Service stopping");
                return task.call();
            }).get();
        } catch (RejectedExecutionException e) { throw new Failure(503,"Generation queue full"); }
        catch (ExecutionException e) {
            if (e.getCause() instanceof Exception) throw (Exception)e.getCause();
            throw new Failure(500,"Inference failure");
        }
    }
    StageFNative.Output generate(JSONObject body) throws Exception {
        return serial(()->{
            Job j=models.parse(body,lock,fallback);
            synchronized (jobs) {
                if (stopping) throw new Failure(503,"Service stopping");
                j.id=++sequence; j.start=now(); current=j;
            }
            try {
                wake.acquire(1805000);
                return runner.generate(j);
            } catch (Exception e) {
                record("FAILED id="+j.id+" "+(e instanceof Failure?e.getMessage():e.getClass().getSimpleName()));
                throw e;
            } finally {
                if (wake.isHeld()) wake.release();
                synchronized (jobs) { current=null; jobs.notifyAll(); }
            }
        });
    }
    void select(JSONObject body) throws Exception {
        serial(()->{
            String m=optText(body,"sd_model_checkpoint",models.model);
            String v=optText(body,"sd_vae",models.vae);
            if (v.equalsIgnoreCase("Automatic") || v.equalsIgnoreCase("None")) v=AUTO;
            runner.select(m,v);
            return null;
        });
    }
    Job cancel() {
        synchronized (jobs) {
            Job j=current;
            if (j!=null) { j.cancelled=true; record("INTERRUPT id="+j.id); }
            return j;
        }
    }
    void interruptAndWait() throws Exception {
        Job j=cancel();
        if (j==null) {
            serial(()->{runner.unload("interrupt-idle",false);return null;});
        } else synchronized (jobs) {
            long limit=now()+15000;
            while (current==j && now()<limit) jobs.wait(100);
            if (current==j) throw new Failure(503,"Interrupt cleanup pending");
        }
    }
    JSONObject progress() throws JSONException {
        Job j=current;
        int step=j==null?0:j.step, total=j==null?0:j.steps;
        double ratio=j==null?0:Math.min(.99,Math.max(.001,(double)step/total));
        JSONObject state=new JSONObject().put("skipped",false).put("interrupted",j!=null && j.cancelled)
                .put("job",j==null?"":"txt2img").put("job_count",j==null?0:1).put("job_no",0)
                .put("sampling_step",step).put("sampling_steps",total);
        return new JSONObject().put("progress",ratio)
                .put("eta_relative",step==0?0:(now()-j.start)*.001*(total-step)/step)
                .put("state",state).put("current_image",JSONObject.NULL).put("textinfo",JSONObject.NULL);
    }
    JSONObject health() throws JSONException {
        Job j=current;
        return models.options().put("status",stopping?"stopping":j==null?"idle":"generating")
                .put("addresses",new JSONArray(http.bound)).put("queue",work.getQueue().size())
                .put("backend",j!=null?j.backend:models.model.equals(GPU)?"gpu_opencl":"qnn_w8a16")
                .put("current_id",j==null?0:j.id).put("turbo_lock",lock).put("gpu_fallback",fallback)
                .put("idle_seconds",idle).put("resident",runner.resident(j!=null));
    }
    void shutdown() {
        if (stopping) return;
        stopping=true;
        if (http!=null) http.close();
        timer.shutdownNow();
        cancel();
        work.shutdown();
        new Thread(()->{
            try {
                if (!work.awaitTermination(35,TimeUnit.SECONDS)) record("WARN draining work");
                while (!work.isTerminated()) work.awaitTermination(1,TimeUnit.SECONDS);
                runner.unload("stop",false);
            } catch (Exception e) { record("STOP "+e.getClass().getSimpleName()); }
            main.post(()->{
                if (online) message="API 已停止";
                online=false; record("STOPPED");
                stopForeground(STOP_FOREGROUND_REMOVE);
                if (live==this) live=null;
                stopSelf();
            });
        },"anima-stop").start();
    }
    public void onDestroy() { shutdown(); super.onDestroy(); }
    @Override public void onTimeout(int startId,int fgsType) { record("Android FGS timeout"); shutdown(); }
}
