# External Instrument Packs (SFZ)

This directory holds downloaded SFZ multisample libraries (gitignored). Only
this README and `manifest.tsv` are tracked in Git.

## Pinning a pack

`scripts/fetch-instruments.sh` refuses to download any entry whose `sha256` or
`url` is `PENDING`. To pin a pack (such as Virtual Playing Orchestra 3 or
VSCO 2 Community Edition):

1. Obtain the official archive URL (for example from the Virtual Playing
   Orchestra or Versilian Studios VSCO 2 CE release page) and verify its
   license (VSCO 2 CE is CC0-1.0; Virtual Playing Orchestra 3 has mixed upstream license terms — TBD, verify before pinning or bundling).
2. Download the archive once and compute its SHA-256 digest:
   ```sh
   shasum -a 256 /path/to/archive.zip
   ```
3. Replace `PENDING` in `assets/instruments/manifest.tsv` (or pass a custom
   file via `--manifest <path>`) with the 64-character lowercase hex digest and
   `https://` URL.

## Usage

```sh
./scripts/fetch-instruments.sh --list
./scripts/fetch-instruments.sh --check
./scripts/fetch-instruments.sh vpo3
./scripts/fetch-instruments.sh --manifest custom.tsv my-pack
```

Load an unpacked `.sfz` instrument in Blood host code via
`bloodshot.load_sfz_bank` (or `bloodshot.load_sfz_bank_lenient`).
