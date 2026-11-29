#!/bin/bash
# Runs as root before the robot program starts (ExecStartPre in germinc.service), once per boot:
# git pull the code folder as its owner; if the pull changed the code, reboot the Pi.
# No network, a timeout or a failed pull: prints why and the robot starts with the code it has.
CODE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DONE_FLAG=/run/germinc-pulled                  # /run is emptied at every boot
COUNT_FILE=/var/lib/germinc-update-reboots     # update reboots in a row, kept across reboots
MAX_REBOOTS=3
PULL_TIMEOUT=20                                # seconds

[ -e "$DONE_FLAG" ] && exit 0                  # already ran this boot (systemd restart after a crash)
touch "$DONE_FLAG"

OWNER="$(stat -c %U "$CODE_DIR")"
OWNER_HOME="$(getent passwd "$OWNER" | cut -d: -f6)"
as_owner() { runuser -u "$OWNER" -- env HOME="$OWNER_HOME" GIT_TERMINAL_PROMPT=0 "$@"; }

before="$(as_owner git -C "$CODE_DIR" rev-parse HEAD)" || { echo "update: not a git folder, skipping"; exit 0; }
if ! as_owner timeout "$PULL_TIMEOUT" git -C "$CODE_DIR" pull --ff-only; then
    echo "update: git pull failed (no network, timeout, or local changes in the way), running current code"
    exit 0
fi
after="$(as_owner git -C "$CODE_DIR" rev-parse HEAD)"

if [ "$before" = "$after" ]; then
    rm -f "$COUNT_FILE"
    echo "update: already up to date"
    exit 0
fi

count="$(cat "$COUNT_FILE" 2>/dev/null)"
[[ "$count" =~ ^[0-9]+$ ]] || count=0
if [ "$count" -ge "$MAX_REBOOTS" ]; then
    echo "update: pulled ${before:0:7} -> ${after:0:7} but already rebooted $count times in a row for updates, not rebooting"
    exit 0
fi
echo $((count + 1)) > "$COUNT_FILE"
echo "update: pulled ${before:0:7} -> ${after:0:7}, rebooting"
systemctl --no-block reboot
sleep 60                                       # keeps the robot program from starting while the reboot begins
