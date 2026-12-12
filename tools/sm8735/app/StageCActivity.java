package com.hexanima.npu;

import android.app.Activity;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Typeface;
import android.os.Bundle;
import android.util.Log;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.TextView;
import java.io.File;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/** Local-only fixed vector. No root, network, shared storage, or external model manager. */
public final class StageCActivity extends Activity {
    private static final String TAG = "HexAnima";
    private static final String PROMPT = "a red fox sitting under a pine tree, snow, soft sunlight, anime illustration";
    private static final AtomicBoolean running = new AtomicBoolean();
    private TextView status, detail;
    private ImageView preview;
    private Button run;
    private CheckBox npuVae;
    private RadioButton base, turbo, npu, gpu, hd;
    private boolean hasTurbo, hasGpu, hasVae, npuTurbo;
    private RadioButton option(RadioGroup group, String text) {
        RadioButton b = new RadioButton(this);
        b.setId(android.view.View.generateViewId());
        b.setText(text);
        b.setTextSize(14);
        group.addView(b);
        return b;
    }
    private String variantKey() {
        if (gpu.isChecked()) return "shaTurboV5OpenCL512";
        if (hd.isChecked()) return "shaTurboV5OpenCL768";
        if (turbo.isChecked()) return npuVae.isChecked() ? "shaTurboV5Npu" : "shaTurboV5Cpu";
        return npuVae.isChecked() ? "shaBaseNpu" : "sha";
    }
    private void showSelection() {
        boolean opencl = !npu.isChecked();
        String size = hd.isChecked() ? "768 × 1024" : "512 × 768";
        detail.setText((opencl ? "Adreno 825  ·  OpenCL" : "Hexagon  ·  QNN W8A16")
                + "    ·    " + size);
        String last = getPreferences(0).getString("last-" + variantKey(), "");
        preview.setImageBitmap(last.isEmpty() ? null : BitmapFactory.decodeFile(last));
        String selection = opencl ? "运行时 LoRA  ·  1.0" :
                turbo.isChecked() ? "Turbo v5   ·   CFG 1.0" : "Base   ·   CFG 3.5";
        status.setText(selection + (last.isEmpty() ? "   ·   已就绪" : "   ·   上次结果"));
        run.setText(last.isEmpty() ? "生成固定样本" : "重复验证");
    }
    private void updateControls(boolean enabled) {
        boolean qnn = npu.isChecked();
        npu.setEnabled(enabled);
        gpu.setEnabled(enabled && hasGpu);
        hd.setEnabled(enabled && hasGpu);
        base.setEnabled(enabled && qnn);
        turbo.setEnabled(enabled && qnn && hasTurbo);
        npuVae.setVisibility(qnn ? android.view.View.VISIBLE : android.view.View.GONE);
        npuVae.setEnabled(enabled && qnn && hasVae);
        run.setEnabled(enabled && (qnn || hasGpu));
    }
    private RadioButton route(RadioGroup group, String text) {
        RadioButton b = option(group, text);
        b.setTextSize(13);
        b.setLayoutParams(new RadioGroup.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        return b;
    }
    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }
    private TextView label(LinearLayout layout, String value, int size, int color) {
        TextView t = new TextView(this);
        t.setText(value);
        t.setTextSize(size);
        t.setTextColor(color);
        t.setPadding(0, dp(3), 0, dp(5));
        layout.addView(t);
        return t;
    }
    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(dp(24), dp(20), dp(24), dp(20));
        layout.setBackgroundColor(0xff11191b);
        label(layout, "HEXANIMA    /    " + Compat.soc() + "    ·    " + Compat.archLabel(), 13, 0xff86dcc1);
        label(layout, "Anima 2B", 31, 0xfff1f7f5).setTypeface(Typeface.DEFAULT_BOLD);
        detail = label(layout, "Hexagon  ·  QNN W8A16    ·    512 × 768", 14, 0xffc5d6d3);
        RadioGroup routes = new RadioGroup(this);
        routes.setOrientation(LinearLayout.HORIZONTAL);
        layout.addView(routes);
        npu = route(routes, "NPU\n512×768");
        gpu = route(routes, "GPU\n512×768");
        hd = route(routes, "GPU\n768×1024");
        boolean gpuBuild = new File(getApplicationInfo().nativeLibraryDir,"libsdcli_gpu.so").canExecute();
        hasGpu = gpuBuild && new File(getFilesDir(),"gpu_anima/.ready").isFile();
        if (!gpuBuild) routes.setVisibility(android.view.View.GONE);
        boolean hdOnce = gpuBuild && new File(getFilesDir(),"run-hd-once").delete();
        boolean gpuOnce = gpuBuild && new File(getFilesDir(),"run-gpu-once").delete();
        routes.check(hdOnce ? hd.getId() : gpuOnce ? gpu.getId() : npu.getId());
        RadioGroup modes = new RadioGroup(this);
        modes.setOrientation(LinearLayout.HORIZONTAL);
        layout.addView(modes);
        base = option(modes, "Base  20 步    ");
        turbo = option(modes, "Turbo v5  4 步");
        hasTurbo = new File(getFilesDir(),"turbo_v5/.ready").isFile();
        turbo.setEnabled(hasTurbo);
        boolean turboOnce = new File(getFilesDir(),"run-turbo-once").delete();
        boolean baseOnce = new File(getFilesDir(),"run-once").delete();
        npuTurbo = hasTurbo && (turboOnce || (!baseOnce && getPreferences(0).getBoolean("turbo",false)));
        modes.check(npuTurbo || hdOnce || gpuOnce ? turbo.getId() : base.getId());
        npuVae = new CheckBox(this);
        npuVae.setText("TAEW 解码使用 NPU");
        hasVae = new File(getFilesDir(),"decoder_v73/vae.bin").isFile() &&
                         new File(getApplicationInfo().nativeLibraryDir,"libvaerun.so").canExecute();
        npuVae.setEnabled(hasVae);
        npuVae.setChecked(hasVae);
        layout.addView(npuVae);
        label(layout, "Qwen3 CPU    ·    Euler    ·    Seed 12345", 13, 0xffc5d6d3);
        preview = new ImageView(this);
        preview.setScaleType(ImageView.ScaleType.FIT_CENTER);
        preview.setContentDescription("Anima 2B 输出");
        layout.addView(preview, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        label(layout, PROMPT, 14, 0xffe2ebea);
        status = label(layout, "等待本地模型", 14, 0xff86dcc1);
        run = new Button(this);
        run.setText("生成固定样本");
        layout.addView(run);
        setContentView(layout);
        File pack = new File(getFilesDir(), "common_v73");
        if (Compat.animaBackend() != Compat.Backend.QNN_W8A16 || !new File(pack, ".ready").isFile()) {
            run.setEnabled(false);
            status.setText("需要 SM8735 与已校验的 common_v73 本地模型");
            return;
        }
        updateControls(true);
        if ((hdOnce || gpuOnce) && !hasGpu) {
            Log.e(TAG,"Stage E missing gpu_anima");
            status.setText("请先导入 GPU 原始权重和 LoRA");
            return;
        } else if (turboOnce && !hasTurbo) {
            Log.e(TAG,"Stage D missing turbo_v5");
            status.setText("请先导入 Turbo v5");
            turboOnce = false;
        } else showSelection();
        modes.setOnCheckedChangeListener((g, id) -> {
            if (npu.isChecked()) npuTurbo = turbo.isChecked();
            showSelection();
        });
        routes.setOnCheckedChangeListener((g, id) -> {
            modes.check(!npu.isChecked() || npuTurbo ? turbo.getId() : base.getId());
            updateControls(true);
            showSelection();
        });
        npuVae.setOnCheckedChangeListener((v, checked) -> showSelection());
        run.setOnClickListener(v -> launch(pack));
        // run-as can schedule a single test without exposing an intent to run arbitrary commands.
        if (turboOnce || baseOnce || gpuOnce || hdOnce) launch(pack);
    }

    private void launch(File pack) {
        if (!running.compareAndSet(false,true)) return;
        updateControls(false);
        preview.setKeepScreenOn(true);
        final boolean opencl = !npu.isChecked();
        final int width = hd.isChecked() ? 768 : 512;
        final int height = hd.isChecked() ? 1024 : 768;
        final boolean fast = turbo.isChecked();
        final int steps = fast ? 4 : 20;
        final int calls = fast ? 1 : 2;
        final boolean useNpuVae = !opencl && npuVae.isChecked();
        final String shaKey = variantKey();
        status.setText(opencl ? "正在准备 OpenCL 和 LoRA…" : "正在载入 28 个 DiT 块…");
        new Thread(() -> {
            File dir = new File(getFilesDir(), "run-" + System.currentTimeMillis());
            try {
                if (!dir.mkdir()) throw new IllegalStateException("无法创建测试目录");
                for (String name : new String[]{"anima.sh",opencl ? "anima_gpu.sh" : "anima_v73.sh"}) {
                    try (InputStream stream = getAssets().open(name)) {
                        Files.copy(stream, new File(dir, name).toPath(), StandardCopyOption.REPLACE_EXISTING);
                    }
                }
                File png = new File(dir, "result.png");
                ProcessBuilder process = new ProcessBuilder("/system/bin/sh", new File(dir,"anima.sh").getPath(),
                        PROMPT, "12345", png.getPath()).directory(dir).redirectErrorStream(true)
                        .redirectOutput(new File(dir, "job.log"));
                Map<String,String> env = process.environment();
                env.put("A", dir.getPath());
                env.put("S", pack.getPath());
                env.put("BIN", getApplicationInfo().nativeLibraryDir);
                env.put("HEXARCH", Compat.dspArch());
                env.put("W", Integer.toString(width));
                env.put("H", Integer.toString(height));
                env.put("ANIMA_BACKEND", opencl ? Compat.Backend.GPU_OPENCL.id : Compat.animaBackend().id);
                if (opencl) {
                    File cache = new File(getCacheDir(), "ggml-opencl");
                    Files.createDirectories(cache.toPath());
                    env.put("ANIMA_GPU_CACHE", cache.getPath());
                    env.put("ANIMA_GPU_DIR", new File(getFilesDir(),"gpu_anima").getPath());
                } else {
                    env.put("V", useNpuVae ? "1" : "0");
                    env.put("ANIMAD_VAE_BIN", new File(getFilesDir(),"decoder_v73/vae.bin").getPath());
                }
                env.put("ANIMA_VARIANT", fast ? "turbo_v5" : "base");
                env.put("STEPS", Integer.toString(steps));
                env.put("CFG", fast ? "1.0" : "3.5");
                Log.i(TAG, "start " + dir + " " + env.get("ANIMA_BACKEND") + " " + env.get("ANIMA_VARIANT")
                        + " V=" + (opencl ? "OpenCL" : env.get("V")) + " size=" + width + "x" + height
                        + " uid=" + android.os.Process.myUid());
                long start = android.os.SystemClock.elapsedRealtime();
                Process child = process.start();
                while (!child.waitFor(1, java.util.concurrent.TimeUnit.SECONDS)) {
                    if (opencl) {
                        long sec = (android.os.SystemClock.elapsedRealtime() - start) / 1000;
                        runOnUiThread(() -> status.setText("OpenCL 生成中    ·    " + sec + " 秒"));
                        continue;
                    }
                    int i = 0;
                    while (i < steps*calls && new File(dir, "req/r0/out_"+i+".bin.done").exists()) i++;
                    String phase = i == 0 ? "加载模型与编码提示词" : i == steps*calls ? "解码图像"
                            : "DiT 去噪   " + (i/calls) + " / " + steps;
                    runOnUiThread(() -> status.setText(phase));
                }
                int rc = child.exitValue();
                Log.i(TAG, "finish " + dir + " rc=" + rc);
                if (rc != 0) throw new IllegalStateException("运行失败，返回码 " + rc + "，详见 job.log");
                Bitmap image = BitmapFactory.decodeFile(png.getPath());
                if (image == null || image.getWidth() != width || image.getHeight() != height)
                    throw new IllegalStateException("输出尺寸异常");
                StringBuilder digest = new StringBuilder();
                for (byte b : MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(png.toPath())))
                    digest.append(String.format("%02x", b & 255));
                String previous = getPreferences(0).getString(shaKey, "");
                String check = previous.isEmpty() ? "首轮完成" : previous.contentEquals(digest) ? "两次 PNG 一致" : "两次 PNG 有差异";
                getPreferences(0).edit().putString("last-"+shaKey, png.getPath()).putBoolean("turbo",npuTurbo)
                        .putString(shaKey, digest.toString()).apply();
                Log.i(TAG, "sha256=" + digest);
                runOnUiThread(() -> {
                    preview.setImageBitmap(image);
                    status.setText(check + "    SHA-256   " + digest.substring(0,16) + "…");
                    run.setText("重复验证");
                });
            } catch (Exception e) {
                Log.e(TAG, opencl ? "Stage E" : "Stage D", e);
                runOnUiThread(() -> status.setText(e.toString()));
            } finally {
                running.set(false);
                runOnUiThread(() -> {
                    updateControls(true);
                    preview.setKeepScreenOn(false);
                });
            }
        }, "Anima-SM8735").start();
    }
}
