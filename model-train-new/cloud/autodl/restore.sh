#!/usr/bin/env bash
# bash /root/autodl-fs/MotionLab/restore.sh NAME [RELEASE]
# Never merge an archive into an in-progress experiment.
set -euo pipefail
umask 077
share=$(readlink -f /root/autodl-fs)
mountpoint -q "$share"
mountpoint -q /root/autodl-tmp
[[ "$(stat -c %d "$share")" != "$(stat -c %d /root/autodl-tmp)" ]]
store="$share/MotionLab"
name=${1:?provide a fresh local run name}
release=${2:-$(cat "$store/current")}
for id in "$name" "$release"; do
    [[ "$id" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,87}$ ]] || exit 2
done
root=/root/autodl-tmp/motionlab
mkdir -p "$root"
[[ "$(realpath "$root")" = "$root" ]]
dest="$root/$name"
if [[ ! -L "$dest" && -f "$dest/.restored" && "$(cat "$dest/.restored")" = "$release" && -x "$dest/runtime/bin/python3.12" && -f "$dest/env.sh" ]]; then
    echo "Reusing $dest. No archive was unpacked."
    echo "source $dest/env.sh"
    exit 0
fi
[[ ! -e "$dest" && ! -L "$dest" ]] || { echo "Choose a fresh name. Existing run left intact." >&2; exit 2; }
dir=$(mktemp -d "$root/.restore.XXXXXXXX")
trap 'if [[ -d "$dir" && "$dir" == "$root"/.restore.* ]]; then rm -rf -- "$dir"; fi' EXIT
manifest="$store/releases/$release/sha256"
[[ $(wc -l <"$manifest") = 2 ]]
for part in runtime project; do
    hash=$(awk -v p="$part" '$2==p {print $1}' "$manifest")
    [[ "$hash" =~ ^[0-9a-f]{64}$ ]]
    if [[ "$part" == runtime ]]; then
        shared="$root/.runtime-$hash"
        if [[ ! -L "$shared" && -f "$shared/.verified" && "$(cat "$shared/.verified")" = "$hash" && -x "$shared/bin/python3.12" ]]; then
            ln -s "$shared" "$dir/runtime"
            echo "Reusing the verified data disk runtime."
            continue
        fi
        [[ ! -e "$shared" && ! -L "$shared" ]]
    fi
    archive="$store/objects/$hash.tar.gz"
    bytes=$(stat -c %s "$archive")
    needed=$((bytes * 3 + 1000000000))
    [[ $(df --output=avail -B1 "$root" | tail -1) -gt $needed ]] || { echo "Insufficient data disk space for $part" >&2; exit 3; }
    cp "$archive" "$dir/$part.tar.gz"
    (cd "$dir" && printf '%s  %s.tar.gz\n' "$hash" "$part" | sha256sum -c -)
    tar -xzf "$dir/$part.tar.gz" --no-same-owner -C "$dir"
    rm "$dir/$part.tar.gz"
    if [[ "$part" == runtime ]]; then
        ln -s python3.12 "$dir/runtime/bin/python"
        ln -s python3.12 "$dir/runtime/bin/python3"
        printf '%s\n' "$hash" > "$dir/runtime/.verified"
        mv -Tn "$dir/runtime" "$shared"
        [[ ! -e "$dir/runtime" ]]
        ln -s "$shared" "$dir/runtime"
    fi
done
(
    source "$dir/env.sh"
    "$PY" check.py
)
printf '%s\n' "$release" > "$dir/.restored"
mv -Tn "$dir" "$dest"
[[ ! -e "$dir" ]]
echo "source $dest/env.sh"
