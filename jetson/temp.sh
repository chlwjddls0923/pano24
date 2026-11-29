#!/bin/bash
# Jetson 온도·팬·전력 한 줄 출력. usage: bash jetson/temp.sh [--header]
# 열: 시각, cpu/gpu/soc0/tj 온도(°C), 팬 PWM(0~255), 팬 rpm, 보드 입력 전력(W)
if [ "$1" = "--header" ]; then echo "time,cpu_c,gpu_c,soc0_c,tj_c,fan_pwm,fan_rpm,power_w"; exit; fi
t() { for z in /sys/class/thermal/thermal_zone*; do [ "$(cat $z/type)" = "$1" ] && echo $(( $(cat $z/temp) / 1000 )) && return; done; echo -1; }
pwm=$(cat /sys/class/hwmon/hwmon*/pwm1 2>/dev/null | head -1)
rpm=$(for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = pwm_tach ] && cat $h/rpm; done)
pw=$(for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = ina3221 ] && echo "scale=2; $(cat $h/in1_input) * $(cat $h/curr1_input) / 1000000" | bc; done)
echo "$(date +%H:%M:%S),$(t cpu-thermal),$(t gpu-thermal),$(t soc0-thermal),$(t tj-thermal),${pwm:-},${rpm:-},${pw:-}"
