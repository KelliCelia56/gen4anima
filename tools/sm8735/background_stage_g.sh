#!/system/bin/sh
# adb shell input only. Never write cgroups or change system policy.
set -eu
pkg=com.hexanima.npu.sm8735
app=com.baibaoge.mobile
pid=$(pidof "$pkg")
uid=$(awk '/^Uid:/{print $2}' /proc/$pid/status)
cg=/sys/fs/cgroup$(awk -F: '$1=="0"{print $3}' /proc/$pid/cgroup)
focus() { dumpsys window | grep mCurrentFocus | head -1; }
snapshot() {
    date '+%F %T %Z'
    focus
    echo "API pid=$pid uid=$uid"
    cat "$cg/cgroup.events"
    dumpsys power | grep -E 'PARTIAL_WAKE_LOCK.*(HexAnima:api|termux:service-wakelock)' || true
    dumpsys greezer | grep -E "(LM FZ .* $uid( |\\])|THAW uid = $uid|UID $uid:|FreeformSmallWin uid = $uid)" | tail -5 || true
}
check_api() {
    rc=0
    for host in 127.0.0.1 localhost; do
        curl -fsS --max-time 4 -w " $host HTTP=%{http_code} seconds=%{time_total}\n" http://$host:7860/health || rc=$?
    done
    return $rc
}
front() {
    a=$(focus)
    echo "$a" | grep -F "$1/" || { echo 'Unexpected front app, stop driving UI'; exit 2; }
}
front "$app"
dumpsys activity services "$pkg" | grep -E 'isForeground|startRequested'
dumpsys deviceidle whitelist | grep -F ",$pkg,"
cmd appops get "$pkg" | grep 10008 || true
getenforce
cat /proc/$pid/attr/current | tr -d '\000'
echo
snapshot
check_api
for target in com.miui.calculator com.android.settings com.miui.calculator; do
    front "$app"
    if [ "$target" = com.miui.calculator ]; then
        am start -W -a android.intent.action.MAIN -c android.intent.category.APP_CALCULATOR -p "$target"
    else
        am start -W -a android.settings.SETTINGS -p "$target"
    fi
    sleep 3
    front "$target"
    snapshot
    am start -W -a android.intent.action.MAIN -c android.intent.category.LAUNCHER -f 0x10200000 -n "$app/.LauncherDefault"
    sleep 3
    front "$app"
    snapshot
done
echo 'idle begin (no HTTP)'
for n in 1 2 3 4 5 6; do
    sleep 10
    snapshot
done
echo 'idle end'
check_api
test "$(pidof "$pkg")" = "$pid"
front "$app"
