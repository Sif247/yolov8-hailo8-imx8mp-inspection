#!/usr/bin/env bash

set -euo pipefail

# =========================
# PWM FAN CONTROL
# =========================

PWM_CHIP=0
PWM_CHANNEL=0
PWM_FREQUENCY=100000   # 100 kHz

PWM_BASE="/sys/class/pwm/pwmchip${PWM_CHIP}"
PWM_PATH="${PWM_BASE}/pwm${PWM_CHANNEL}"

RED="\e[31m"
GREEN="\e[32m"
YELLOW="\e[33m"
GRAY="\e[90m"
RESET="\e[0m"

PWM_PERIOD=0

# =========================
# INIT PWM
# =========================

initialize_pwm() {

    if [ ! -d "$PWM_BASE" ]; then
        echo -e "${RED}ERROR: PWM chip not found${RESET}"
        exit 1
    fi

    # export channel if needed
    if [ ! -d "$PWM_PATH" ]; then
        echo "$PWM_CHANNEL" > "${PWM_BASE}/export"
        sleep 0.5
    fi

    PWM_PERIOD=$((1000000000 / PWM_FREQUENCY))

    echo "$PWM_PERIOD" > "${PWM_PATH}/period"
}

# =========================
# ENABLE PWM
# =========================

enable_pwm() {
    echo 1 > "${PWM_PATH}/enable"
}

# =========================
# DISABLE PWM
# =========================

disable_pwm() {
    echo 0 > "${PWM_PATH}/enable"

    echo -e "${YELLOW}Fan OFF${RESET}"
}

# =========================
# SET SPEED
# =========================

set_speed() {

    local percent=$1

    if [ "$percent" -lt 0 ] || [ "$percent" -gt 100 ]; then
        echo -e "${RED}ERROR: Speed must be between 0 and 100${RESET}"
        exit 1
    fi

    enable_pwm

    local duty=$((PWM_PERIOD * percent / 100))

    echo "$duty" > "${PWM_PATH}/duty_cycle"

    echo -e "${GREEN}Fan speed set to ${percent}%${RESET}"
}

# =========================
# STATUS
# =========================

show_status() {

    local enabled
    local duty

    enabled=$(cat "${PWM_PATH}/enable")
    duty=$(cat "${PWM_PATH}/duty_cycle")

    local percent=$((duty * 100 / PWM_PERIOD))

    echo -e "${GRAY}PWM STATUS${RESET}"
    echo "Enabled : $enabled"
    echo "Duty     : $duty"
    echo "Speed    : ${percent}%"
}

# =========================
# HELP
# =========================

show_help() {
    echo "Usage:"
    echo "  fanctl --on"
    echo "  fanctl --off"
    echo "  fanctl --speed <0-100>"
    echo "  fanctl --status"
}

# =========================
# MAIN
# =========================

main() {

    initialize_pwm

    case "${1:-}" in

        --on)
            set_speed 100
            ;;

        --off)
            disable_pwm
            ;;

        --speed)

            if [ $# -lt 2 ]; then
                echo -e "${RED}ERROR: Missing speed value${RESET}"
                exit 1
            fi

            set_speed "$2"
            ;;

        --status)
            show_status
            ;;

        *)
            show_help
            exit 1
            ;;
    esac
}

main "$@"