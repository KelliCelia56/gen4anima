package com.hexanima.npu;

import android.app.*;
import android.content.Intent;
import android.content.SharedPreferences;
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
    static final String STOP="stop",LOCAL="local",CANCEL="cancel",WAKE="wake",HR="hr";
    static final String PREFS="api-preferences";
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
    PowerManager.WakeLock wake,serviceWakeLock;
    SharedPreferences prefs;
    volatile boolean autoHr;
    boolean wantsWake;
    boolean awake() { return serviceWakeLock!=null && serviceWakeLock.isHeld(); }
    void updateWake() {
        if (online && !stopping && wantsWake) {
            if (!awake()) serviceWakeLock.acquire();
        } else if (awake()) serviceWakeLock.release();
        record("SERVICE_WAKE held="+awake());
    }
    void saveOptions(boolean auth) {
        prefs.edit().putBoolean("running",true).putBoolean("auth",auth)
                .putInt("port",port).putInt("idle",idle).putBoolean("lock",lock)
                .putBoolean("fallback",fallback).putBoolean("lan",lan)
                .putBoolean(WAKE,wantsWake).putBoolean(HR,autoHr).apply();
    }
    Intent restore() {
        if (!prefs.getBoolean("running",false) || prefs.getBoolean("auth",false)) return null;
        return new Intent(this,StageFService.class).putExtra("port",prefs.getInt("port",7860))
                .putExtra("idle",prefs.getInt("idle",300)).putExtra("lock",prefs.getBoolean("lock",true))
                .putExtra("lan",prefs.getBoolean("lan",false)).putExtra("fallback",prefs.getBoolean("fallback",true))
                .putExtra(WAKE,prefs.getBoolean(WAKE,true)).putExtra(HR,prefs.getBoolean(HR,false));
    }
    String lastNotice="";
    public IBinder onBind(Intent i) { return null; }
    public void onCreate() {
        super.onCreate();
        getSystemService(NotificationManager.class).createNotificationChannel(
                new NotificationChannel(CHANNEL,"Anima 推理服务",NotificationManager.IMPORTANCE_LOW));
        wake=getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"HexAnima:generate");
        wake.setReferenceCounted(false);
        prefs=getSharedPreferences(PREFS,MODE_PRIVATE);
        serviceWakeLock=getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"HexAnima:api");
        serviceWakeLock.setReferenceCounted(false);
        models=new StageFModels(getFilesDir());
        runner=new StageFNative(this,models);
    }
    Notification notice(String detail) {
        int flags=PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT;
        PendingIntent ui=PendingIntent.getActivity(this,1,new Intent(this,StageFActivity.class),flags);
        PendingIntent stop=PendingIntent.getService(this,2,new Intent(this,StageFService.class).setAction(STOP),flags);
        PendingIntent toggle=PendingIntent.getService(this,3,new Intent(this,StageFService.class).setAction(WAKE),flags);
        Notification.Builder n=new Notification.Builder(this,CHANNEL).setSmallIcon(android.R.drawable.ic_menu_gallery)
                .setOngoing(true).setOnlyAlertOnce(true).setContentIntent(ui)
                .setContentTitle("HexAnima  ·  "+address()).setContentText(detail)
                .setStyle(new Notification.BigTextStyle().bigText(detail));
        if (online) n.addAction(new Notification.Action.Builder(null,awake()?"释放唤醒锁":"获取唤醒锁",toggle).build());
        return n.addAction(new Notification.Action.Builder(null,"停止服务",stop).build()).build();
    }
    String address() { return online?String.join("  ",http.bound):"本机生成"; }
    String detail() {
        Job j=current;
        StageFNative.Daemon d=runner.daemon;
        String status=j!=null?"生图中  "+j.step+"/"+j.steps+"  "+j.backend:
                stopping?"正在关闭":"空闲";
        return status+(online?(awake()?" · 已持锁":" · 未持锁"):"")+" · "+(j!=null?j.title:d==null?models.model+" · 未加载":d.title+(d.serving?" · 常驻":" · 加载中"));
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
        if (intent==null) {
            if (online) return START_STICKY;
            intent=restore();
            if (intent==null) { message="请重新输入认证后启动"; stopSelf(); return START_NOT_STICKY; }
        }
        String action=intent.getAction();
        if (STOP.equals(action)) { shutdown(); return START_NOT_STICKY; }
        if (CANCEL.equals(action)) { cancel(); if (live==null) stopSelf(); return online?START_STICKY:START_NOT_STICKY; }
        if (WAKE.equals(action) || HR.equals(action)) {
            if (online && !stopping) {
                if (WAKE.equals(action)) {
                    wantsWake=intent.getBooleanExtra(WAKE,!wantsWake);
                    updateWake();
                } else autoHr=intent.getBooleanExtra(HR,autoHr);
                prefs.edit().putBoolean(WAKE,wantsWake).putBoolean(HR,autoHr).apply();
                refresh();
                return START_STICKY;
            }
            if (live==null) stopSelf();
            return START_NOT_STICKY;
        }
        if (stopping) return START_NOT_STICKY;
        boolean local=LOCAL.equals(action);
        if (live==null) {
            live=this;
            port=intent.getIntExtra("port",7860);
            idle=intent.getIntExtra("idle",300);
            lock=intent.getBooleanExtra("lock",true);
            fallback=intent.getBooleanExtra("fallback",true);
            lan=intent.getBooleanExtra("lan",false);
            wantsWake=intent.getBooleanExtra(WAKE,true);
            autoHr=intent.getBooleanExtra(HR,false);
            startForeground(7860,notice("正在启动"));
            if (!local) {
                try {
                    if (port<1024 || port>65535 || port==8000 || idle<5 || idle>86400)
                        throw new IllegalArgumentException();
                    String credentials=intent.getStringExtra("credentials");
                    http=new StageFHttp(this,credentials);
                    http.listen();
                    online=true;
                    updateWake();
                    saveOptions(credentials!=null && !credentials.isEmpty());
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
                    StageFNative.Output out=submit(body,body.optBoolean("preview",false),true);
                    File file=new File(getFilesDir(),"local-f.png");
                    Files.write(file.toPath(),out.png);
                    preview=now(); message="已生成 · "+out.info.getLong("elapsed_ms")+" ms";
                } catch (Failure e) { message=e.getMessage(); record("LOCAL "+message); }
                catch (Exception e) { message="本机生成失败"; record("LOCAL "+e.getClass().getSimpleName()); }
                finally { if (!online) main.post(this::shutdown); }
            },"anima-local").start();
        }
        refresh();
        return online?START_STICKY:START_NOT_STICKY;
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
        return submit(body,false,false);
    }
    StageFNative.Output submit(JSONObject body,boolean extra,boolean local) throws Exception {
        return serial(()->{
            double scale=StageFUpscale.scale(body,extra,!local && autoHr);
            Job j=extra?new Job():models.parse(body,lock,fallback);
            if (extra) { j.title="Real-ESRGAN"; j.backend="qnn_w8a16_sr"; j.steps=1; }
            synchronized (jobs) {
                if (stopping) throw new Failure(503,"Service stopping");
                j.id=++sequence; j.start=now(); current=j;
            }
            try {
                wake.acquire(1805000);
                StageFNative.Output result;
                if (extra) {
                    byte[] png=local?Files.readAllBytes(new File(getFilesDir(),"local-f.png").toPath())
                            :StageFUpscale.decode(body.optString("image",""));
                    result=new StageFNative.Output(png,new JSONObject());
                } else result=runner.generate(j);
                return scale>1?StageFUpscale.run(runner,j,result,scale):result;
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
                .put("service_wake",awake()).put("default_hr",autoHr)
                .put("idle_seconds",idle).put("resident",runner.resident(j!=null));
    }
    void shutdown() {
        if (stopping) return;
        stopping=true;
        updateWake();
        if (online) prefs.edit().putBoolean("running",false).apply();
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
