# Parallel Mac Render Farm (`render_macs`)

`scripts/farm/render_macs` (backed by the standalone pure-Blood `tools/farm/`
workspace, built on demand to `target/bloodshot-farm`) distributes a single
pre-built macOS `bloodshot` executable across any number of local or remote
Apple Silicon Macs over SSH. Worker machines do not need the Blood compiler,
toolchain, or source checkout.

Each worker renders batches using the film binary's native `--stills <dir> --at f0,f1,... --no-audio`
interface (one scene bake per batch). Output PNGs are verified for PNG magic bytes
and written atomically to `<out>/frame_000000.png` alongside a `manifest.json`
summary. Remote staging directories are removed after each run unless `--keep-remote`
is passed.

## Quick start

### Two local-network Macs (weighted 3:1)

Assigns contiguous frame blocks proportional to worker weight, minimizing scene
startup overhead:

```bash
./scripts/farm/render_macs \
  --binary target/my_film \
  --frames 0..239 \
  --worker render@mac-01.example:3 \
  --worker render@mac-02.example:1 \
  --out target/frames \
  --extra-args "--fps 24"
```

Include the current machine with `local` (or `local:2`) to avoid SSH overhead on
that worker.

### Fleet JSON (10 cloud Apple Silicon Macs)

Create `fleet.json`:

```json
[
  {
    "name": "node-01",
    "host": "render@mac-01.example",
    "weight": 1.0,
    "port": 22,
    "ssh_key": "~/.ssh/id_ed25519",
    "oidn_lib": "/opt/oidn/lib/libOpenImageDenoise.dylib",
    "env": {
      "BLOODSHOT_DENOISE_AUX": "prefilter"
    }
  },
  {
    "name": "node-02",
    "host": "render@mac-02.example",
    "weight": 1.0,
    "port": 22
  }
]
```

Run against the fleet and mux the finished sequence locally into BT.709 H.264:

```bash
./scripts/farm/render_macs \
  --binary target/my_film \
  --frames f0..f239 \
  --fleet fleet.json \
  --out target/frames \
  --mux target/my_film.mp4 \
  --fps 24 \
  --extra-args "--fps 24 --size 1920x1080"
```

Setting `oidn_lib` (per worker or via `--oidn-lib`) sets `BLOODSHOT_DENOISE=oidn`
and `BLOODSHOT_OIDN_LIB=<path>` for that worker's invocation.

### Dynamic queue mode (avoiding stragglers)

When frame render times vary widely across a shot or hardware fluctuates, use
work-stealing batches:

```bash
./scripts/farm/render_macs \
  --binary target/my_film \
  --frames 0..239 \
  --fleet fleet.json \
  --schedule queue \
  --batch-size 4 \
  --retries 2 \
  --out target/frames
```

Use `--batch-size N` in `weighted` mode as well when you want to cap per-process
memory on long shots (default `0` runs each worker's entire shard in one process).

### Dry run and resume

Inspect the exact shard partition, weights, asset count, and commands without
opening any SSH connection:

```bash
./scripts/farm/render_macs \
  --binary target/my_film \
  --frames 0..239 \
  --worker render@mac-01.example:3 \
  --worker render@mac-02.example:1 \
  --out target/frames \
  --dry-run
```

Re-run an interrupted job with `--resume` to skip outputs that pass strict
PNG/EXR validation (plus any `.sha256` sidecar) and carry a matching `.job`
fingerprint sidecar for the film binary, render mode, output format, and
forwarded arguments. Missing, corrupt, or mismatched outputs (including frames
from an older render) are re-rendered automatically; `--env`, `--oidn-lib`, and
staged assets are excluded from the fingerprint so callers can resume without
repeating them.

## Preflight and asset safety

- **Preflight (default on):** before staging a remote worker, checks `uname -s == Darwin`,
  `uname -m == arm64` (and Mach-O architecture compatibility), `sw_vers -productVersion`,
  and free disk space (`--min-disk-gib`, default `5.0`). Pass `--no-preflight` to skip.
  A warning is logged if active workers mix different macOS major versions.
- **Audio and secrets stay local:** `--asset` stages only the explicitly named
  repo-relative files or directories, preserving relative paths. Path traversal (`..`),
  paths outside `--root`, `target/`, internal directories (`.git`, `.blood`), and
  credential files (`.env*`, `*.pem`, `*.key`, private SSH keys) are rejected.
  Audio extensions (`.wav`, `.aiff`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac`) and
  audio folders under `assets/` are rejected unless `--allow-audio` is passed.
  `--no-audio` is appended automatically to the film binary invocation; mux and
  master final audio locally.
- **Cleanup:** remote staging defaults to `/tmp/bloodshot-farm-<run_id>` and is
  validated as a normalized, safe subpath before `rm -rf`.

## Running tests

```bash
(
  cd tools/farm
  unset BLOOD_DB
  blood load .
  blood lint . --frozen
  blood test farm_unit_tests.blood farm_e2e_tests.blood --frozen
)
```
