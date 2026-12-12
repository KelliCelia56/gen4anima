#!/system/bin/sh
# External observer. Never execute the app as root or change KGSL settings.
set -eu
pkg=com.hexanima.npu.sm8735
case "$1" in
  gpu-*) dir="/data/local/tmp/hexanima-sm8735/stage-e/$1";;
  run-*) dir="/data/user/0/$pkg/files/$1";;
  *) exit 64;;
esac
case "$1" in *[!0-9a-zA-Z-]*) exit 64;; esac
cd "$dir"
tries=0
until test -s gpu.pid; do
    tries=$((tries+1))
    if [ "$tries" -gt 100 ]; then exit 124; fi
    sleep .1
done
read -r pid <gpu.pid
case "$pid" in *[!0-9]*|'') exit 65;; esac
proc=/proc/$pid
kgsl=/sys/class/kgsl/kgsl/proc/$pid
echo "# pid=$pid date=$(date +%F_%T) selinux=$(getenforce)"
grep -E '^(Name|Uid|Gid):' "$proc/status" |sed 's/^/# /'
echo "# domain=$(tr -d '\000' <"$proc/attr/current")"
echo "# ms rss_KiB hwm_KiB swap_KiB kernel_B kernel_max_B user_B user_max_B mapped_B unmapped_B imported_B freq_Hz"
counter() {
    if [ -r "$1" ]; then
        read -r value < "$1" || value=NA
        printf '%s ' "$value"
    else
        printf 'NA '
    fi
}
i=0
while [ -r "$proc/status" ] && [ ! -f gpu.exit ]; do
    if [ "$i" = 2 ] || [ "$i" = 30 ]; then
        awk '/libvulkan|vulkan.adreno|libOpenCL|libGLESv2_adreno|libsdcli_gpu|libllvm-glnext|\/dev\/kgsl/{print "# map " $NF}' "$proc/maps" |sort -u
    fi
    ts=$(date +%s%3N)
    # The process may exit between the loop test and opening /proc. Only
    # suppress an open failure when the process has actually gone away.
    usage=$(awk '/^VmRSS:/{rss=$2}/^VmHWM:/{hwm=$2}/^VmSwap:/{sw=$2}END{printf "%d %d %d",rss,hwm,sw}' "$proc/status" 2>/dev/null) || {
        if [ ! -e "$proc/status" ] || [ -f gpu.exit ]; then break; fi
        echo "cannot read status for pid $pid" >&2
        exit 74
    }
    printf '%s %s ' "$ts" "$usage"
    for name in kernel kernel_max user user_max gpumem_mapped gpumem_unmapped imported_mem;do
        counter "$kgsl/$name"
    done
    counter /sys/class/kgsl/kgsl-3d0/devfreq/cur_freq
    echo
    i=$((i+1)); sleep .2
done
echo "# observer samples=$i"
