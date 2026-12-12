package com.hexanima.npu;

import android.app.*;
import android.content.*;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.os.*;
import android.provider.Settings;
import android.text.InputType;
import android.view.*;
import android.widget.*;
import java.io.File;
import java.net.*;
import java.util.*;
import org.json.*;
import static com.hexanima.npu.StageFModels.*;

public final class StageFActivity extends Activity {
    static final int DARK=0xff0b131c, PANEL=0xff15222f, INK=0xfff1f7fa, MUTED=0xffa6bac9,
            ACCENT=0xff80e6ce, FIELD=0xff203344;
    final Handler main=new Handler(Looper.getMainLooper());
    LinearLayout root,card;
    EditText port,idle,credentials,prompt,neg,seed;
    TextView status,battery,log,endpoint;
    Switch lan,lock,fallback,serviceWake,autoHr,localHr;
    SharedPreferences prefs;
    boolean syncing;
    Spinner mode;
    Button api,local,enlarge;
    ImageView image;
    long displayed;
    String ip;
    int dp(int n) { return Math.round(n*getResources().getDisplayMetrics().density); }
    GradientDrawable bg(int color,int r) {
        GradientDrawable d=new GradientDrawable(); d.setColor(color); d.setCornerRadius(dp(r)); return d;
    }
    <T extends View> T add(LinearLayout parent,T v,int height) {
        boolean row=parent.getOrientation()==LinearLayout.HORIZONTAL;
        LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(row?0:-1,height<0?height:dp(height),row?1:0);
        p.setMargins(0,dp(6),row && parent.getChildCount()==0?dp(8):0,0);
        parent.addView(v,p);
        return v;
    }
    TextView label(LinearLayout parent,String s,int size,int color,boolean bold) {
        TextView t=add(parent,new TextView(this),-2);
        t.setText(s);t.setTextColor(color);t.setTextSize(size);t.setLineSpacing(dp(2),1);
        if (bold) t.setTypeface(Typeface.DEFAULT_BOLD);
        return t;
    }
    void panel(String title) {
        card=add(root,new LinearLayout(this),-2);
        card.setOrientation(LinearLayout.VERTICAL);card.setBackground(bg(PANEL,18));
        card.setPadding(dp(16),dp(8),dp(16),dp(16));
        label(card,title,19,INK,true);
    }
    LinearLayout row() { return add(card,new LinearLayout(this),-2); }
    Button button(LinearLayout p,String s,boolean primary,View.OnClickListener listener) {
        Button b=add(p,new Button(this),48); b.setAllCaps(false); b.setText(s); b.setTextSize(14);
        b.setTextColor(primary?DARK:ACCENT);b.setBackground(bg(primary?ACCENT:FIELD,12));
        b.setOnClickListener(listener); return b;
    }
    EditText input(LinearLayout p,String hint,String initial,int type) {
        EditText t=add(p,new EditText(this),-2);t.setTextSize(15);t.setBackground(bg(DARK,10));
        t.setInputType(type);t.setHint(hint);t.setText(initial);t.setHintTextColor(MUTED);t.setTextColor(INK);
        t.setMinHeight(dp(46));t.setPadding(dp(12),dp(8),dp(12),dp(8)); return t;
    }
    Switch toggle(String text,boolean on) {
        Switch s=add(card,new Switch(this),39); s.setText(text); s.setTextColor(INK);
        s.setTextSize(15);s.setChecked(on);return s;
    }
    void toast(String s) { Toast.makeText(this,s,Toast.LENGTH_SHORT).show(); }
    String lanIp() {
        try {
            for (NetworkInterface adapter:Collections.list(NetworkInterface.getNetworkInterfaces()))
                if (adapter.isUp() && !adapter.isLoopback())
                    for (InetAddress a:Collections.list(adapter.getInetAddresses()))
                        if (a instanceof Inet4Address && a.isSiteLocalAddress()) return a.getHostAddress();
        } catch (SocketException ignored) {}
        return null;
    }
    String url() { return "http://"+(lan.isChecked() && ip!=null?ip:"127.0.0.1")+":"+port.getText(); }
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        prefs=getSharedPreferences(StageFService.PREFS,MODE_PRIVATE);
        getWindow().setStatusBarColor(DARK);getWindow().setNavigationBarColor(DARK);
        ScrollView scroll=new ScrollView(this);scroll.setBackgroundColor(DARK);
        root=new LinearLayout(this);root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(16),dp(13),dp(16),dp(32)); scroll.addView(root); setContentView(scroll);
        label(root,"HEXANIMA     /     SM8735",13,ACCENT,true).setLetterSpacing(.12f);
        label(root,"Anima 2B",30,INK,true);
        status=label(root,"",15,ACCENT,true);status.setPadding(0,0,0,dp(8));
        panel("API 服务");
        endpoint=label(card,"",15,ACCENT,false);endpoint.setTextIsSelectable(true);
        LinearLayout actions=row();
        api=button(actions,"启动服务",true,v->{
            if (StageFService.live!=null) command(StageFService.STOP); else launch(false);
        });
        button(actions,"复制地址",false,v->{
            getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("HexAnima",url()));
            toast("已复制 "+url());
        });
        LinearLayout names=row();
        label(names,"端口",13,MUTED,false);label(names,"空闲卸载 · 秒",13,MUTED,false);
        LinearLayout fields=row();
        port=input(fields,"7860","7860",2); idle=input(fields,"300","300",2);
        port.setText(""+prefs.getInt("port",7860)); idle.setText(""+prefs.getInt("idle",300));
        lan=toggle("允许局域网访问   0.0.0.0",prefs.getBoolean("lan",false));
        if (lan.isChecked()) ip=lanIp();
        lan.setOnCheckedChangeListener((v,on)->{
            if (on) { ip=lanIp();toast("局域网使用明文 HTTP，请仅在可信网络使用并设置认证"); }
        });
        credentials=input(card,"可选认证   user:pass","",InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_PASSWORD);
        credentials.setSaveEnabled(false);credentials.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        lock=toggle("锁定 Turbo · 4 步 / CFG 1 / Shift 3",prefs.getBoolean("lock",true));
        fallback=toggle("非 512×768 自动切换 GPU",prefs.getBoolean("fallback",true));
        autoHr=toggle("默认开启 NPU ×2 超分",prefs.getBoolean(StageFService.HR,false));
        autoHr.setOnCheckedChangeListener((v,on)->option(StageFService.HR,on));
        label(card,"默认仅本机 IPv4 / IPv6。停服后可修改设置，密码只在本次服务生效。",13,MUTED,false);
        panel("后台运行");
        serviceWake=toggle("服务常驻唤醒锁",prefs.getBoolean(StageFService.WAKE,true));
        serviceWake.setOnCheckedChangeListener((v,on)->option(StageFService.WAKE,on));
        battery=label(card,"",13,ACCENT,false);
        label(card,"持锁会增加耗电。HyperOS 建议设为无限制 + 开启自启动 + 多任务下拉加锁。",13,MUTED,false);
        LinearLayout system=row();
        button(system,"电池设置",false,v->{
            try {
                if (!ignored() && checkSelfPermission(android.Manifest.permission.REQUEST_IGNORE_BATTERY_OPTIMIZATIONS)
                        ==android.content.pm.PackageManager.PERMISSION_GRANTED)
                    startActivity(new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,packageUri()));
                else startActivity(new Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS));
            } catch (RuntimeException ex) { details(); }
        });
        button(system,"通知权限",false,v->{
            if (Build.VERSION.SDK_INT>=33 && !getSystemService(NotificationManager.class).areNotificationsEnabled())
                requestPermissions(new String[]{android.Manifest.permission.POST_NOTIFICATIONS},100);
            else toast("通知已开启");
        });
        button(card,"自启动 / 应用详情",false,v->{
            try { startActivity(new Intent().setClassName("com.miui.securitycenter",
                    "com.miui.permcenter.autostart.AutoStartManagementActivity")); }
            catch (RuntimeException unavailable) { details(); }
        });
        panel("本机生图");
        mode=add(card,new Spinner(this),48);
        mode.setAdapter(new ArrayAdapter<>(this,android.R.layout.simple_spinner_dropdown_item,new String[]{
            "NPU  ·  Turbo v5   512×768","NPU  ·  Base   512×768","OpenCL  ·  Turbo v5   512×768","OpenCL  ·  Turbo v5   768×1024"}));
        label(card,"提示词",13,MUTED,false);
        prompt=input(card,"提示词",FOX,1|InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        label(card,"负向提示词",13,MUTED,false);
        neg=input(card,"负向提示词",NEG,1|InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        label(card,"种子 · -1 随机",13,MUTED,false);
        seed=input(card,"12345","12345",2|InputType.TYPE_NUMBER_FLAG_SIGNED);
        localHr=toggle("×2 超分",false);
        LinearLayout generate=row();
        local=button(generate,"生成图片",true,v->launch(true));
        button(generate,"中断当前任务",false,v->{if(StageFService.live!=null) command(StageFService.CANCEL);});
        image=add(card,new ImageView(this),-2); image.setAdjustViewBounds(true);
        enlarge=button(card,"当前预览图 ×2 超分",false,v->{
            try {
                JSONObject o=new JSONObject().put("preview",true).put("upscaler_1",StageFUpscale.X2).put("upscaling_resize",2);
                startForegroundService(new Intent(this,StageFService.class).setAction(StageFService.LOCAL).putExtra("job",o.toString()));
            } catch (Exception ex) { toast("无法超分"); }
        });
        if (new File(getFilesDir(),"local-f.png").isFile()) displayed=-1;
        panel("请求记录");
        log=label(card,"",12,MUTED,false);log.setTypeface(Typeface.MONOSPACE);log.setTextIsSelectable(true);
        StageFService running=StageFService.live;
        if (running!=null) {
            port.setText(""+running.port);idle.setText(""+running.idle);
            lan.setChecked(running.lan);lock.setChecked(running.lock);fallback.setChecked(running.fallback);
        }
        consumePrivateTest();
    }
    // Automated launches require a one-use marker in our private files directory.
    // No exported Intent can set a port, enable LAN, or configure credentials.
    void consumePrivateTest() {
        if (StageFService.live!=null) return;
        File files=getFilesDir();
        boolean brief=new File(files,"api-short-once").delete();
        if (!brief && !new File(files,"api-once").delete()) return;
        lan.setChecked(false); credentials.setText(""); port.setText("7860");
        idle.setText(brief?"8":"300"); lock.setChecked(!brief); fallback.setChecked(!brief);
        launch(false);
        main.postDelayed(()->moveTaskToBack(true),1600);
    }
    protected void onNewIntent(Intent intent) { super.onNewIntent(intent); consumePrivateTest(); }
    boolean ignored() { return getSystemService(PowerManager.class).isIgnoringBatteryOptimizations(getPackageName()); }
    android.net.Uri packageUri() { return android.net.Uri.parse("package:"+getPackageName()); }
    void details() {
        try { startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,packageUri())); }
        catch (RuntimeException e) { toast("请在系统设置中查看应用详情"); }
    }
    void option(String key,boolean on) {
        if (syncing) return;
        StageFService s=StageFService.live;
        if (s!=null && s.online) startService(new Intent(this,StageFService.class).setAction(key).putExtra(key,on));
        else prefs.edit().putBoolean(key,on).apply();
    }
    void command(String action) { startService(new Intent(this,StageFService.class).setAction(action)); }
    void launch(boolean direct) {
        try {
            int p=Integer.parseInt(port.getText().toString()),t=Integer.parseInt(idle.getText().toString());
            if (!direct && (p<1024 || p>65535 || p==8000 || t<5 || t>86400)) {
                toast("端口 1024–65535，避开 8000。卸载时间 5–86400 秒"); return;
            }
            Intent i=new Intent(this,StageFService.class).putExtra("port",p).putExtra("idle",t)
                    .putExtra(StageFService.WAKE,serviceWake.isChecked()).putExtra(StageFService.HR,autoHr.isChecked())
                    .putExtra("lan",lan.isChecked()).putExtra("lock",lock.isChecked()).putExtra("fallback",fallback.isChecked());
            if (direct) {
                int index=mode.getSelectedItemPosition();
                JSONObject options=new JSONObject().put("sd_model_checkpoint",index==0?TURBO:index==1?BASE:GPU).put("sd_vae",AUTO);
                JSONObject body=new JSONObject().put("override_settings",options).put("prompt",prompt.getText().toString())
                        .put("negative_prompt",neg.getText().toString()).put("seed",Long.parseLong(seed.getText().toString()))
                        .put("enable_hr",localHr.isChecked()).put("hr_scale",2)
                        .put("width",index==3?768:512).put("height",index==3?1024:768);
                i.setAction(StageFService.LOCAL).putExtra("job",body.toString());
            } else {
                if (prefs.getBoolean("auth",false) && credentials.length()==0) {
                    new AlertDialog.Builder(this).setMessage("之前启用过认证。确定要关闭认证并启动服务吗？")
                        .setNegativeButton("取消",null).setPositiveButton("关闭认证并启动",(dialog,which)->{
                            prefs.edit().putBoolean("auth",false).apply();
                            launch(false);
                        }).show();
                    return;
                }
                i.putExtra("credentials",credentials.getText().toString()); credentials.setText("");
            }
            startForegroundService(i);
        } catch (Exception e) { toast("请检查端口、时间和种子"); }
    }
    final Runnable display=new Runnable() {
        public void run() {
            StageFService s=StageFService.live;
            status.setText(s==null?StageFService.message:s.detail()+"   ·   排队 "+s.work.getQueue().size());
            endpoint.setText(s!=null && s.online?s.address():url()+(lan.isChecked()?" · 局域网":" · localhost"));
            for (View v:new View[]{port,idle,lan,credentials,lock,fallback}) v.setEnabled(s==null);
            api.setText(s==null?"启动服务":"停止服务");
            local.setEnabled(s==null || s.online && !s.stopping && s.current==null);
            if (s!=null && s.online) {
                syncing=true; autoHr.setChecked(s.autoHr); serviceWake.setChecked(s.wantsWake); syncing=false;
            }
            battery.setText("通知"+(getSystemService(NotificationManager.class).areNotificationsEnabled()?"已开启":"未授权")
                    +" · 电池优化"+(ignored()?"已忽略":"生效中")+" · "+(s!=null && s.awake()?"已持锁":"未持锁"));
            enlarge.setEnabled(local.isEnabled() && image.getDrawable()!=null);
            log.setText(StageFService.recent());
            if (displayed!=StageFService.preview) {
                displayed=StageFService.preview;
                image.setImageBitmap(BitmapFactory.decodeFile(getFilesDir()+"/local-f.png"));
                if (displayed>0) toast(StageFService.message);
            }
            main.postDelayed(this,650);
        }
    };
    protected void onResume() {
        super.onResume();
        main.post(display);
    }
    protected void onPause() { main.removeCallbacks(display);super.onPause(); }
}
