#!/system/bin/sh
cd /data/local/tmp/hexanima-sm8735/stage-g || exit 2
export HOME=$PWD TMPDIR=$PWD
pkg=com.hexanima.npu.sm8735
api=$(pidof "$pkg") || exit 2
u=$(awk '/^Uid:/{print $2}' /proc/$api/status)
test -n "$u" || exit 2
marker=done.$$

(
while [ ! -f "$marker" ]; do
   t=$(date +%H:%M:%S.%3N)
   ps -A -o UID,PID,RSS,NAME | awk -v t=$t -v u=$u '$1==u {print t,$2,$3,$4}'
   for pid in $(pidof libsdcli.so); do
       if grep -qE "^Uid:[[:space:]]+$u" /proc/$pid/status 2>/dev/null; then
          awk -v t=$t '/^[0-9a-f]+-/ {q=($0 ~ /qwen_3_06b_base/)} q && /^Size:/{s+=$2} q && /^Rss:/{r+=$2} END{print t,"qwen_map_kb",s+0,r+0}' /proc/$pid/smaps 2>/dev/null
       fi
   done
   sleep .28
done
) > rss.log 2>/dev/null &
sampler=$!
/data/data/com.termux/files/usr/bin/python -B -S test_stage_g.py "$@" 2>&1
rc=$?
touch "$marker"
wait $sampler
rm -f "$marker"
echo rc=$rc
exit $rc
