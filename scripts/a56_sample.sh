#!/system/bin/sh
# One honest telemetry sample for the process passed as $1.
# Printed as one JSON object; no host-side quoting games.
PID="${1:-0}"
if [ -d "/proc/$PID" ]; then
  line=$(awk '/^State:/{s=$2} /^VmRSS:/{r=$2} /^VmSize:/{v=$2} /^Threads:/{t=$2} END{printf "%s %s %s %s", s, r, v, t}' "/proc/$PID/status" 2>/dev/null)
  set -- $line
  state=${1:-?}
  rss=${2:-0}
  vsize=${3:-0}
  threads=${4:-0}
else
  state=gone
  rss=0
  vsize=0
  threads=0
fi
memavail=$(awk '/MemAvailable:/{print $2; exit}' /proc/meminfo)
bt=$(dumpsys battery 2>/dev/null | awk '/temperature/{print $2; exit}')
ap=$(dumpsys thermalservice 2>/dev/null | awk -F'[=,]' '/mName=AP,/{print $2; exit}')
skin=$(dumpsys thermalservice 2>/dev/null | awk -F'[=,]' '/mName=SKIN,/{print $2; exit}')
# The host wraps this fragment into {"t":...,"alive":...,<sample>}.
printf '"state":"%s","rss_kb":%s,"vsize_kb":%s,"threads":%s,"memavail_kb":%s,"battery_tenths_c":%s,"ap_c":%s,"skin_c":%s\n' \
  "$state" "$rss" "$vsize" "$threads" "${memavail:-0}" "${bt:-0}" "${ap:-0}" "${skin:-0}"
