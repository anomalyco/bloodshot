# shellcheck shell=bash
# Narration synthesis (optional fish-narrate) and cue alignment.
# Sourced by scripts/bloodshot.

run_voice() {
  if [[ $# -eq 1 && ( "$1" == --help || "$1" == -h ) ]]; then
    echo "usage: $0 voice <script.md> --voice <name> [--out-dir assets] [--host local|<ssh-host>] [--whisper-model path]"
    echo "       Note: 5 ms RMS cliff .cues.tsv alignment was removed with the legacy Python helpers; not yet ported to Blood."
    exit 0
  fi
  echo "bloodshot voice: removed with the legacy Python helpers (5 ms RMS cliff .cues.tsv alignment is not yet ported to Blood)" >&2
  exit 1
}
