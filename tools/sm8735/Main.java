package com.hexanima.npu.sm8735.probe;

import android.app.Activity;
import android.os.Bundle;
import android.util.Log;
import java.io.File;

public final class Main extends Activity {
    private static final String TAG = "HexAnimaProbe";
    private static native int runProbe(String lib, boolean vendor);
    private static native int runGpu();

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        String dir = getApplicationInfo().nativeLibraryDir;
        boolean vendor = getIntent().getBooleanExtra("vendor", true);
        boolean child = getIntent().getBooleanExtra("child", false);
        boolean gpu = getIntent().getBooleanExtra("gpu", false);
        Log.i(TAG, "app gpu=" + gpu + " vendor=" + vendor + " child=" + child + " nativeDir=" + dir);
        new Thread(() -> {
            try {
                int code;
                if (gpu) {
                    System.loadLibrary("gpu");
                    code = runGpu();
                } else if (child) {
                    // HexAnima starts native worker executables with a separate linker namespace.
                    ProcessBuilder pb = new ProcessBuilder(new File(dir, "libprobecli.so").getPath(),
                            vendor ? "/vendor/lib64" : dir);
                    pb.directory(getFilesDir());
                    pb.environment().put("LD_LIBRARY_PATH", (vendor ? "" : dir + ":") + "/system/lib64:/vendor/lib64");
                    pb.redirectErrorStream(true).redirectOutput(new File(getFilesDir(), "child.log"));
                    code = pb.start().waitFor();
                } else {
                    System.loadLibrary("probe");
                    code = runProbe(dir, vendor);
                }
                Log.i(TAG, "app done exit=" + code);
            } catch (Throwable e) {
                Log.e(TAG, "app failed", e);
            } finally {
                runOnUiThread(this::finish);
            }
        }, "probe").start();
    }
}
