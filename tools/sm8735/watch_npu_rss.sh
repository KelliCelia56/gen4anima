#!/system/bin/sh
# External RSS observer for an existing single Stage D/E run. No writes.
set -eu
case "$1" in *[!0-9a-zA-Z-]*) exit 64;; esac
case "$1" in
    d3-cli-*) cd "/data/local/tmp/hexanima-sm8735/stage-d/$1";;
    run-*) cd "/data/user/0/com.hexanima.npu.sm8735/files/$1";;
    *) exit 64;;
esac
echo '# ms n_processes sum_rss_KiB sum_swap_KiB (sd-cli, animad and QNN workers, shared pages counted per process)'
i=0
while [ "$i" -lt 400 ]; do
    if [ -s job.log ]; then
        grep -q 'animad rc=' job.log && break
        set --
        for p in $(sed -n -e 's/^animad: worker=\([0-9]*\) .*backend=.*/\1/p' -e 's/^.* pid=\([0-9]*\) .*/\1/p' job.log animad.log 2>/dev/null |sort -un); do
            status=/proc/$p/status
            if [ -r "$status" ]; then set -- "$@" "$status"; fi
        done
        if [ "$#" -gt 0 ]; then
            awk -v ms="$(date +%s%3N)" '/^VmRSS:/{n++;r+=$2}/^VmSwap:/{s+=$2} END{print ms,n,r,s}' "$@" 2>/dev/null || true
        fi
    fi
    i=$((i+1))
    sleep .1
done
