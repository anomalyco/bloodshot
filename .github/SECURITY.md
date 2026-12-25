# Security Policy

> [!WARNING]
> **Bloodshot is early pre-alpha (`0.x`) and runs on the Blood version pinned in [`scripts/BLOOD_SHA`](../scripts/BLOOD_SHA) and [`scripts/install-toolchain.sh`](../scripts/install-toolchain.sh). Do not render untrusted films or scenes without OS-level isolation.**

## Report a vulnerability

Report it privately through [GitHub Security Advisories](https://github.com/anomalyco/bloodshot/security/advisories/new). Please do not open a public issue. Include:

- The component and version (`bloodshot --version`) or commit.
- Your operating system and architecture.
- The smallest reproducer that shows the problem, and its impact.

We will acknowledge your report, work on a fix with you, and coordinate disclosure. Only the latest release and `dev` receive fixes.

## What is in scope

- **Native rendering and media bindings** (`src/mac/`, `src/linux/`, `src/win/`, `tools/frames/`): memory-safety bugs when decoding untrusted images, videos, EXR frames, glTF/OBJ geometry, or project/IPC inputs.
- **CLI, installer and self-update** (`src/cli/`, `.github/release/install.sh`, `scripts/install-toolchain.sh`): flaws in download verification, code-signature or ed25519 signature checks, receipt handling, or archive extraction.
- **Build and release tooling** (`.github/workflows/`, `.github/release/`, `thorn.js`): anything that exposes release credentials or alters a published artifact.

## Trust boundaries

- **Films are programs:** Compiling or running a `.blood` film executes code with your normal user permissions. It is not a sandbox.
- **Build cache:** Delete any `.blood/` or `target/` directory that came from an untrusted copy of the repository and let Blood rebuild it.
- **Windows and Linux headless support** are experimental throughout `0.x`.
