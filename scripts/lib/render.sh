# shellcheck shell=bash
# Film, project, tracking, performance, inspection, golden, and render subcommands.
# Sourced by scripts/bloodshot.

# Run the compiled film from the repo root and let it parse every edit.
run_film() (
  cd "$ROOT"
  exec "$EXAMPLE_BIN" "$@"
)

run_performance() {
  case "${1:-}" in
    sample)
      shift
      build_if_needed src/cli/performance_sample.blood
      exec "$EXAMPLE_BIN" "$@"
      ;;
    verify)
      shift
      exec node "$ROOT/scripts/performance/verify.mjs" "$@"
      ;;
    *)
      build_if_needed src/cli/performance.blood
      BLOODSHOT_ROOT="${BLOODSHOT_NATIVE_ROOT:-$ROOT}" exec "$EXAMPLE_BIN" "$@"
      ;;
  esac
}

run_pictures() {
  for arg in "$@"; do
    if [[ "$arg" == --help || "$arg" == -h ]]; then
      cat <<'EOF'
usage: bloodshot pictures [NAME ...] [--approve]
Render the check pictures, one at a time, and compare them with assets/pictures/*.png.

  bloodshot pictures                    Check all. Exit 1 if any picture changed.
  bloodshot pictures glow text          Check only these.
  bloodshot pictures --approve [glow]   Replace the approved pictures that changed, and say how much.

A changed picture is written to target/pictures/NAME.diff.png: approved, new, difference x16.
Every new render stays in target/pictures/NAME.png. To add a picture, write a project to
assets/pictures/NAME.json with a marker called look, then approve it.
EOF
      exit 0
    fi
  done
  if [[ $OSTYPE != darwin* ]]; then
    echo "bloodshot pictures: the approved pictures come from Metal; run this on a Mac" >&2
    exit 2
  fi
  build_if_needed src/cli/picture_host.blood
  cd "$ROOT"
  export BLOODSHOT_PROJECT_HOST="$EXAMPLE_BIN"
  exec "$BLOOD" run tools/picture_check.blood -- "$@"
}

run_track() {
  if [[ $# -eq 1 && ( "$1" == --help || "$1" == -h ) ]]; then
    cat <<'EOF'
Usage: bloodshot track --input FILE --to END --roi X,Y,W,H [--from START] [--reference N] [--model MODEL] [--mask FILE] [--recover|--adaptive] [--grid 5|9] [--wall SECTIONS]

Track a rectangle in the first video stream's encoded pixel coordinates.
  --from START    First source frame, inclusive (default 0)
  --to END        Exclusive end frame, up to 100000 frames per run
  --reference N   Absolute seed picture in [START, END), default START
  --roi X,Y,W,H   Placement rectangle at the reference; also the initial search area without --mask
  --model MODEL   translation | similarity (default) | affine | homography | surface | cylinder
  --grid 5|9      Surface or cylinder: vertices per axis (default 9)
  --wall SECTIONS Cylinder only: top_x,top_y,radius,bottom_x,bottom_y,radius[,degrees[,interior[,max_gap]]]
  --mask FILE     Track inside the union of include polygons minus all subtract polygons
  --recover       Homography only: verify against the reference throughout;
                  resume after two consecutive verified poses. Incompatible with --mask.
  --adaptive      Homography only: use alternate reference images for a moving
                  textured plane. May reacquire after loss. Choose this or --recover.

Mask JSON (one key holds for the whole shot):
{"version":1,"include":[{"keys":[{"at":0,"value":[[20,20],[300,20],[300,180],[20,180]]}]}],"subtract":[]}
Use the same keys format for moving exclusions. "at" is an absolute source frame.
Vertices are integer [x,y] source pixels, independent of --roi. Use simple rings
without a repeated closing point. Keys must increase, keeping vertex order,
count and winding. Vertices interpolate linearly and hold outside the key range.
Limits: 1 MiB, 8 polygons, 64 vertices across polygons per frame, 256 keys total.
Invalid masks fail. Insufficient visible support reports loss.

With --adaptive, use an ROI of at least 64x64. Optional --mask defines seed
texture at the reference only: one strictly convex include polygon of 3..32 vertices,
area >=4096 px², a single key and no exclusions. Pick stationary texture on the
same plane. The artwork still maps from the ROI or its own pin.surface.
Example: bloodshot track --input shot.mov --to 360 --reference 80 --roi 640,590,460,250 --model homography --adaptive --mask wood.json > plane.json

Before the reference: buffered up to 512 MiB of gray pixels at a time
(64 pictures per chunk at UHD), decoding longer spans backward in chunks.
Bidirectional mode accepts up to 4096x2160 pixels.
Anchor JSON on stdout: chronological rows. Each 3x3 matrix maps from the reference,
which is recorded when different from START. Only --recover and --adaptive can resume after loss.
Draw pin surfaces on the reference; pin.in remains an absolute picture.
Example: bloodshot track --input shot.mp4 --to 90 --roi 180,200,128,96 > track.json
Use bloodshot project schema --section pin to attach artwork.

Surface JSON reports a triangular grid with per-vertex confidence and null geometry
on loss. Draw --roi at --reference N (default START). Tracking runs independently
in both directions. Omit --mask and --recover. Use 2..10000 frames, up to 64 MiB
of JSON. W,H must be at least 128;
both (X,Y) and (X+W,Y+H) must be pixel centers inside the frame.
Example: bloodshot track --input shot.mp4 --to 90 --reference 42 --roi 190,270,640,420 --model surface --grid 9

Cylinder uses the same mesh format. Draw --roi and --wall at --reference N.
Mark the centers and apparent radii of two cross sections on the straight
printed wall, excluding the lid and shoulder.
Keep --roi inside the wall (at least grid-1 pixels per side). Use radii >=14 px
and centers >=40 px apart. Optional: transverse angle clockwise from +X (0°),
sampled fraction of each radius (0.40..0.94, default 0.81), and retry budget
(0..8 lost pictures, default 5). After longer gaps start a new track.
Example: bloodshot track --input shot.mov --to 120 --model cylinder --wall 510,170,103,490,590,95 --roi 460,222,80,352 > label.json
Use pin.plate for variable frame rate footage and retimed plate clips.
EOF
    exit 0
  fi
  build_if_needed src/cli/track_points.blood
  exec "$EXAMPLE_BIN" "$@"
}

run_frames() {
  if [[ $WINDOWS == 1 ]]; then
    echo "bloodshot frames: use review on Windows" >&2
    exit 1
  fi
  EXAMPLE_NAME=bloodshot-frames
  EXAMPLE_ENTRY=frames.main
  EXAMPLE_BIN="$ROOT/target/$EXAMPLE_NAME"
  bloodshot_inputs=("$ROOT/tools/frames")
  if needs_rebuild "$EXAMPLE_BIN"; then compile_example cache >&2; fi
  export BLOODSHOT_FRAMES_FONT="$ROOT/assets/fonts/ibm-plex-mono-400.ttf"
  exec "$EXAMPLE_BIN" "$@"
}

run_params() {
  if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
    echo 'usage: bloodshot params <film> [--set NAME=VALUE ...]   List current values as JSON'
    if [[ $# -eq 0 ]]; then
      exit 2
    fi
    exit 0
  fi
  ex="$1"; shift
  build_if_needed "$ex"
  run_film --params --json "$@"
}

run_inspect_or_frame() {
  if [[ $# -lt 2 || "$1" == --help || "$1" == -h ]]; then
    echo 'usage: bloodshot inspect <film> <time> [flags]             JSON layout and timeline'
    echo '       bloodshot frame <film> <time> <out.png> [flags]     Match the video shutter'
    echo 'Time: f34, 500ms or 1.5s. Use --shutter-samples 1 for a crisp frame.'
    if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
      exit 0
    fi
    exit 2
  fi
  ex="$1"; at="$2"; shift 2
  if [[ "$cmd" == frame && ( $# -eq 0 || "$1" == --* ) ]]; then
    echo 'usage: bloodshot frame <film> <time> <out.png> [flags]' >&2; exit 2
  fi
  build_if_needed "$ex"
  if [[ "$cmd" == inspect ]]; then
    run_film --dump-layout "$at" --json "$@"
  else
    out="$(caller_path "$1")"; shift
    run_film --still "$out" --at "$at" --match-render "$@"
  fi
}

run_proof() {
  if [[ $# -lt 2 || "$1" == --help || "$1" == -h ]]; then
    echo 'usage: bloodshot proof <film> <out-stem> --at 210,259,260,351 --size 800x734 --samples 1 [--scale 1] [--replay 260]'
    echo '       Write <out-stem>.jpg and .json with compiler, reader and per-frame timings.' \
      'Extra flags: blood run tools.proof_slice.main -- --help'
    if [[ $# -eq 0 || ( "$1" != --help && "$1" != -h ) ]]; then
      exit 2
    fi
    exit 0
  fi
  ex="$1"; out="$(caller_path "$2")"; shift 2
  mkdir -p "$ROOT/target"
  profiles="$(mktemp -d "$ROOT/target/.proof.XXXXXX")"
  trap 'rm -rf "$profiles"' EXIT
  build_if_needed "$ex"
  export BLOODSHOT_ROOT="${BLOODSHOT_NATIVE_ROOT:-$ROOT}"
  build_tool proof_slice
  "$TOOL_BIN" "$EXAMPLE_BIN" "$out" --trace --profiles "$profiles" "$@"
}

run_strip() {
  if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
    echo 'usage: bloodshot strip <film> [out.png] [--frames 12] [--cols 4] [--set NAME=VALUE ...]'
    echo '       [--around CUE [--pad 250ms]] [--from f34] [--to f154]  Includes the first and last displayed frame.'
    if [[ $# -eq 0 ]]; then
      exit 2
    fi
    exit 0
  fi
  ex="${1:-}"
  shift || true
  build_if_needed "$ex"
  out="$ROOT/target/${EXAMPLE_NAME}_strip.png"
  if [[ $# -gt 0 && "${1:-}" != --* ]]; then
    out="$(caller_path "$1")"
    shift
  fi
  run_film --strip "$out" "$@"
}

run_beats() {
  ex="${1:-}"
  shift || true
  build_if_needed "$ex"
  dir="$ROOT/target/${EXAMPLE_NAME}_beats"
  if [[ $# -gt 0 && "${1:-}" != --* ]]; then
    dir="$(caller_path "$1")"
    shift
  fi
  run_film --beats "$dir" "$@"
}

cleanup_golden() {
  if [[ -d "$scratch/pkg" ]]; then
    chmod -R u+w "$scratch/pkg"
  fi
  rm -rf "$scratch" "$scratch_cache"
}

run_golden() {
  usage="usage: $0 golden [<film>|--all] [--update]"
  choice="" mode=check
  for arg in "$@"; do
    case "$arg" in
      --update) mode=update; continue ;;
      --help|-h) echo "$usage"; exit 0 ;;
      --all) ;;
      -*) echo "$usage" >&2; exit 2 ;;
    esac
    if [[ -n "$choice" || -z "$arg" ]]; then
      echo "$usage" >&2
      exit 2
    fi
    choice="$arg"
  done
  cd "$ROOT"
  films=()
  if [[ -z "$choice" || "$choice" == --all ]]; then
    while IFS= read -r film; do
      [[ -n "$film" ]] && films+=("$film")
    done < <(list_examples --names)
  else
    resolve_example "$choice"
    films+=("$EXAMPLE_NAME")
  fi

  # One leaf driver for all films. Like dag_prefixes, stage a private workspace so that
  # the host stays independent of the leaves and no production entry point changes.
  mkdir -p target/golden goldens
  runner="$ROOT/target/golden/runner$BIN_SUFFIX"
  scratch="$(mktemp -d "$ROOT/target/golden/.run.XXXXXXXX")"
  scratch_cache="$(mktemp -d "${TMPDIR:-/tmp}/bloodshot-golden-cache.XXXXXX")"
  trap cleanup_golden EXIT
  if needs_rebuild "$runner" "$ROOT/scripts/bloodshot" "$ROOT/scripts/lib"; then
    require_linux_ui_headers || return 1
    : > "$scratch/started"
    cp -cR workspace.blood src tools pkg "$scratch/" 2>/dev/null || cp -R workspace.blood src tools pkg "$scratch/"
    driver="$scratch/src/examples/flagship/golden_driver.blood"
    mkdir -p "$(dirname "$driver")"
    cat > "$driver" <<'BLOOD'
namespace bloodshot.golden_driver
fn main() -> u8 {
    provide { std.sys.SystemFs, std.sys.SystemEnv, std.sys.SystemStdio, ui.WindowHost, bloodshot.Host, bloodshot.TextHost } {
        let args = std.os.args()
        if args.len() != 3 { return 2u8 }
        let film = args[0]
        try {
BLOOD
    # Use the scene constructor each main hands to run_cli (including optional arguments).
    while IFS= read -r film; do
      resolve_example "$film"
      builder="$(sed -nE '/^(pub )?fn main\(/,/^}/s/.*(Result\.Ok|run_cli)\(([[:alnum:]_]+\((\.None)?\))\?\).*/\2/p' "$EXAMPLE_FILE" | head -n 1)"
      # Parameterized films resolve overrides in main; use their default constructor here.
      if [[ -z "$builder" ]] && grep -qE "^(pub )?fn ${film}_scene\(\)" "$EXAMPLE_FILE"; then
        builder="${film}_scene()"
      fi
      [[ -n "$builder" ]] || continue
      printf '            if film == "%s" { bloodshot.golden_beats(%s.%s?, film, args[1], args[2])?; return 0u8 }\n' \
        "$film" "${EXAMPLE_ENTRY%.main}" "$builder" >> "$driver"
    done < <(list_examples --names)
    cat >> "$driver" <<'BLOOD'
            std.sys.Stdio.eprintln("golden: cannot resolve the scene constructor in $film.main")
            2u8
        } catch {
            bloodshot.Error { detail, .. } => { std.sys.Stdio.eprintln("golden: $film: $detail"); 1u8 }
        }
    }
}
BLOOD
    scratch_cache_env="$scratch_cache"
    if [[ $WINDOWS == 1 ]]; then scratch_cache_env="$(cygpath -w "$scratch_cache")"; fi
    (cd "$scratch" && unset BLOOD_DB && BLOOD_CACHE_DIR="$scratch_cache_env" "$BLOOD" build bloodshot.golden_driver.main -o "$scratch/runner") >&2
    [[ -f "$scratch/runner" ]] || mv "$scratch/runner$BIN_SUFFIX" "$scratch/runner"
    reject_linux_ui_stub_bin "$scratch/runner" "golden_driver" "./scripts/bloodshot golden" || return 1
    publish_build "$scratch/runner" "$runner" "$scratch/started" "${bloodshot_inputs[@]}" "$ROOT/scripts/bloodshot" "$ROOT/scripts/lib"
  fi
  echo "golden: 960x540 @ 1x; each 30px tile allows ±1 in RGBA means and standard deviations; repeats must match exactly"
  failed=0
  for film in "${films[@]}"; do
    if ! ( "$runner" "$film" "$scratch/beats" pair && "$runner" "$film" "$scratch/beats" "$mode" ); then
      failed=1
    fi
    rm -rf "$scratch/beats"
  done
  exit "$failed"
}

run_render() {
  if [[ "${1:-}" == --help || "${1:-}" == -h || $# -eq 0 ]]; then
    cat <<'USAGE'
usage: bloodshot render <film> [out.mp4] [options]
  --from f34 --to f154          Exact half-open frame range (120 frames)
  --from 500ms --to 2.5s        Or use timestamps; bare numbers are milliseconds
  --fps 60 --size 1920x1080     Output rate and dimensions
  --layout-size                 Render at 1 px per layout point (keeps framing, fps, shutter, audio)
  --shutter-samples auto        Or 1..16; --shutter-deg 0..360
  --shutter-range 0..60:8       Per-range [START, END) shutter taps (1..16); repeatable or comma-separated
  --set SPOT_IN=+500ms          Adjust a named cue. See bloodshot params <film>.
  --around SPOT_IN              Render the revised action. --from or --to overrides that edge.
  --pad 250ms                   Add pre/post-roll to the cue (or f12 for twelve frames on each side)
  --beat NAME | --chunk k/N     Isolate a beat or a GOP-aligned part
  --resume                      Stage frames atomically and skip completed ones after interruption
  --backend auto|avfoundation|ffmpeg|vaapi|nvenc|mf   --no-audio   --timeout SECONDS
  --strict-audio-qa             Require extended pre-render mix checks (default advisory; --loop checks the seam)
  --preset master|print|prores|web-vp9|social-x|draft|previs
Example: ./scripts/bloodshot render copper_relay target/cut.mp4 --from f30 --to f150
Run bloodshot render <film> --help for all binary options. For footage: bloodshot project --help.
USAGE
    if [[ $# -eq 0 ]]; then
      exit 2
    fi
    exit 0
  fi
  render_timeout="${BLOODSHOT_RENDER_TIMEOUT:-0}"
  render_pos=()
  render_flags=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --timeout)
        render_timeout="${2:?--timeout needs seconds}"
        shift 2
        ;;
      --timeout=*)
        render_timeout="${1#--timeout=}"
        shift
        ;;
      --*|-o)
        render_flags+=("$1")
        if [[ $# -gt 1 && "${2:-}" != --* ]]; then
          case "$1" in
            --still|--stills|--trace-detail|--temporal-merge|--views|--at|--strip|--cols|--frames|--beats|--fps|--size|--scale|--backend|--crf|\
            --film-grain|--beat|--around|--pad|--from|--to|--audio-out|--audio-copy|--audio-bitrate|--preset|--chunk|--shutter-samples|--shutter-range|\
            --shutter-deg|--shutter-kernel|--dump-layout|--crop|--out|-o|--render|--set|--params-json|\
            --pick|--pick-dist|--export-glb)
              render_flags+=("$2")
              shift
              ;;
          esac
        fi
        shift
        ;;
      *)
        render_pos+=("$1")
        shift
        ;;
    esac
  done
  if [[ -n "$render_timeout" && "$render_timeout" != "0" ]]; then
    local raw_timeout="$render_timeout"
    if ! [[ "$render_timeout" =~ ^[0-9]+$ ]]; then
      echo "bloodshot render: invalid --timeout '$raw_timeout' (expected integer seconds >= 1)" >&2
      exit 2
    fi
    # Strip leading zeros before arithmetic so values like 08/010 are base-10, not octal.
    render_timeout="${render_timeout#"${render_timeout%%[!0]*}"}"
    if [[ -z "$render_timeout" ]] || (( ${#render_timeout} > 18 )) || (( 10#$render_timeout < 1 )); then
      echo "bloodshot render: invalid --timeout '$raw_timeout' (expected integer seconds >= 1)" >&2
      exit 2
    fi
  else
    render_timeout=0
  fi
  ex="${render_pos[0]:-}"
  if [[ ${#render_pos[@]} -gt 2 ]]; then
    echo "bloodshot render: unexpected positional argument '${render_pos[2]}'; see bloodshot render --help" >&2
    exit 2
  fi
  build_if_needed "$ex"
  out="$(caller_path "${render_pos[1]:-$ROOT/target/${EXAMPLE_NAME}.mp4}")"
  if (( 10#$render_timeout > 0 )); then
    wd_flag="$ROOT/target/.bloodshot_wd_$$.timeout"
    rm -f "$wd_flag"
    # Exec inside the backgrounded shell directly (not the subshell function
    # run_film) so render_pid is the film binary itself, not a wrapper shell.
    { cd "$ROOT" && exec "$EXAMPLE_BIN" --render "$out" ${render_flags[@]+"${render_flags[@]}"}; } &
    render_pid=$!
    (
      # Background sleep and close inherited stdio so SIGTERM cancels the
      # timer immediately without leaving a child holding caller pipes open.
      sleep_pid=""
      # Include jobs -p so a SIGTERM landing between "sleep &" and "sleep_pid=$!"
      # still cancels the newly spawned sleep child.
      trap 'for p in $sleep_pid $(jobs -p); do if [[ "$p" != "$render_pid" ]]; then kill "$p" 2>/dev/null || true; fi; done; exit 0' TERM INT
      sleep "$render_timeout" &
      sleep_pid=$!
      wait "$sleep_pid" 2>/dev/null || exit 0
      sleep_pid=""
      if kill -0 "$render_pid" 2>/dev/null; then
        : > "$wd_flag"
        win_pid=""
        if [[ -r "/proc/$render_pid/winpid" ]]; then
          read -r win_pid < "/proc/$render_pid/winpid" 2>/dev/null || win_pid=""
          win_pid="${win_pid%$'\r'}"
        fi
        kill -TERM "$render_pid" 2>/dev/null || true
        sleep 2 &
        sleep_pid=$!
        wait "$sleep_pid" 2>/dev/null || exit 0
        sleep_pid=""
        kill -KILL "$render_pid" 2>/dev/null || true
        # MSYS kill can miss a native Windows child; taskkill requires the Windows PID.
        if [[ "$win_pid" =~ ^[0-9]+$ ]] && kill -0 "$render_pid" 2>/dev/null && command -v taskkill >/dev/null 2>&1; then
          MSYS_NO_PATHCONV=1 taskkill /F /T /PID "$win_pid" >/dev/null 2>&1 || true
        fi
      fi
    ) </dev/null >/dev/null 2>&1 &
    wd_pid=$!
    rc=0
    wait "$render_pid" 2>/dev/null || rc=$?
    kill "$wd_pid" 2>/dev/null || true
    wait "$wd_pid" 2>/dev/null || true
    if [[ -f "$wd_flag" ]]; then
      rm -f "$wd_flag"
      echo "bloodshot render: timed out after ${render_timeout}s rendering $EXAMPLE_NAME -> $out" >&2
      exit 124
    fi
    exit "$rc"
  else
    run_film --render "$out" ${render_flags[@]+"${render_flags[@]}"}
  fi
}
