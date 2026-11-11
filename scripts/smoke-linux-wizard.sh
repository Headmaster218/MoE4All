#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${MOE4ALL_PYTHON:-python3}"
tmp_parent="${TMPDIR:-/tmp}"
if [[ -n ${MOE4ALL_WORK_ROOT:-} ]]; then
    tmp_parent="$MOE4ALL_WORK_ROOT/tmp/moe4all"
    mkdir -p -- "$tmp_parent"
fi
tmp="$(mktemp -d "$tmp_parent/moe4all-linux-smoke.XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
"$python" "$root/scripts/test_linux_tools.py"
"$python" "$root/scripts/test_benchmark_hardware.py" --fixture-root "$tmp/hardware"
bash "$root/scripts/test-linux-wizard.sh"

mkdir -p "$tmp/package" "$tmp/settings"
cp "$root/Start-INFR-Wizard-Linux.sh" "$tmp/package/"
printf '#!/bin/sh\nprintf "STUB_LAUNCHED\\n"\n' > "$tmp/package/infr"
chmod +x "$tmp/package/infr"
export XDG_CONFIG_HOME="$tmp/settings"
unset INFR_API_KEY
for mode in run serve bench; do
    out="$(bash "$tmp/package/Start-INFR-Wizard-Linux.sh" --dry-run --mode "$mode" --model '/models/model with spaces.gguf' --profile aggressive </dev/null)"
    [[ "$out" == *"$mode"* && "$out" == *device.auto_profile=aggressive* && "$out" != *STUB_LAUNCHED* ]]
done
[[ ! -e "$tmp/settings/infr/wizard-state.json" ]]
[[ ! -e "$tmp/package/gui-data/wizard-state.json" ]]
out="$(bash "$tmp/package/Start-INFR-Wizard-Linux.sh" --dry-run --mode serve --model model.gguf --mtp head.gguf --parallel 2 --mtp-k 2 </dev/null)"
[[ "$out" == *spec.k=4* && "$out" == *"--temp 0"* ]]
if bash "$tmp/package/Start-INFR-Wizard-Linux.sh" --mode serve --model model.gguf --addr 0.0.0.0:8080 --no-api-key </dev/null >"$tmp/rejected" 2>&1; then
    printf 'Unauthenticated EOF launch was not rejected\n' >&2
    exit 1
fi
! grep -q STUB_LAUNCHED "$tmp/rejected"
if [ "$(uname -s)" = Linux ]; then
    bash "$tmp/package/Start-INFR-Wizard-Linux.sh" --mode serve --model model.gguf --no-api-key --yes </dev/null >"$tmp/launched"
    grep -q STUB_LAUNCHED "$tmp/launched"
    [[ -f "$tmp/package/gui-data/wizard-state.json" ]]
    [[ ! -e "$tmp/settings/infr/wizard-state.json" ]]
    # The real CI packager and the single-SH runtime must agree on the manifest/archive.
    "$python" "$root/scripts/linux_release.py" package --root "$root" --binary "$tmp/package/infr" --output "$tmp/dist" --version 0.10.0 > "$tmp/archive-path"
    source "$root/Start-INFR-Wizard-Linux.sh"
    extract_package "$(< "$tmp/archive-path")" "$tmp/extracted" 0.10.0
    ! find "$tmp/extracted" -name '*.py' -print -quit | grep -q .
    bash "$tmp/extracted/Start-INFR-Wizard-Linux.sh" --dry-run --mode serve --model model.gguf --profile aggressive > "$tmp/extracted-command"
    grep -q device.auto_profile=aggressive "$tmp/extracted-command"
    # Exercise the other architecture with fixture scripts. A package from the other architecture
    # must be rejected on this host, then accepted when the host architecture is simulated.
    host_platform=$(linux_platform)
    case $host_platform in
        Linux-x86_64) other_platform=Linux-aarch64; other_machine=aarch64 ;;
        Linux-aarch64) other_platform=Linux-x86_64; other_machine=x86_64 ;;
        *) exit 1 ;;
    esac
    "$python" "$root/scripts/linux_release.py" package --root "$root" --binary "$tmp/package/infr" --output "$tmp/other-dist" --version 0.10.0 --platform "$other_platform" > "$tmp/other-archive-path"
    if extract_package "$(< "$tmp/other-archive-path")" "$tmp/wrong-arch" 0.10.0; then
        printf 'Wrong-architecture package was accepted\n' >&2; exit 1
    fi
    (
        uname() { case ${1-} in -s) printf Linux ;; -m) printf '%s' "$other_machine" ;; *) return 1 ;; esac; }
        extract_package "$(< "$tmp/other-archive-path")" "$tmp/other-extracted" 0.10.0
    )
fi
printf 'smoke-linux-wizard: all checks passed\n'
