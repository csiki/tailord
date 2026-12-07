#!/bin/bash
# Log memory pressure (PSI) + used/cache GiB every 30 s while oops units run. oomd kills at user-slice pressure > 50% for 20 s.
while true; do
  p=$(awk '/some/{print $2}' /proc/pressure/memory); u=$(cat /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/memory.pressure 2>/dev/null | awk '/some/{print $2}')
  echo "$(date +%T) sys_$p user_$u $(free -g | awk '/Mem:/{print "used="$3"G cache="$6"G avail="$7"G"}') v3t=$(systemctl --user show oops-v3t -p MemoryCurrent --value | awk '{printf "%.1fG", $1/2^30}')"
  sleep 30
done
