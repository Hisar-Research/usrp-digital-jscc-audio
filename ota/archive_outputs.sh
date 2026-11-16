#!/usr/bin/env bash
# Move the outputs of earlier OTA runs out of ota/ before a new measurement.
#
# The receiver appends to its CSVs, so old rows would otherwise mix into the
# new run. Moves the reference and received audio, the captures and the
# metric CSVs into ota_runs/<date_time>/ at the repository root (or into the
# folder given as the first argument). Nothing is deleted.
#
#   ./archive_outputs.sh                # -> ../ota_runs/20261111_141500/
#   ./archive_outputs.sh /data/run_a    # -> /data/run_a/
set -euo pipefail

cd "$(dirname "$0")"
dest="${1:-../ota_runs/$(date +%Y%m%d_%H%M%S)}"

items=(
    original_audio
    received_audio_superpacket_soft
    ota_captures
    pesq_results_superpacket_soft_txgain.csv
    estoi_results_superpacket_soft_txgain.csv
    sisdr_results_superpacket_soft_txgain.csv
)

found=()
for item in "${items[@]}"; do
    [[ -e "$item" ]] && found+=("$item")
done

if [[ ${#found[@]} -eq 0 ]]; then
    echo "Nothing to move: ota/ has no earlier outputs."
    exit 0
fi

mkdir -p "$dest"
for item in "${found[@]}"; do
    if [[ -e "$dest/$item" ]]; then
        echo "Stopped: $dest/$item already exists." >&2
        exit 1
    fi
done
mv "${found[@]}" "$dest/"
echo "Moved to $dest:"
printf '  %s\n' "${found[@]}"
