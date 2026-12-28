# Windows native build

HawkEars is built on Windows because Nuitka standalone applications are
platform-specific. The build uses 64-bit Python 3.12, PyTorch 2.8.0 with its
CUDA 12.6 runtime, Nuitka 4.1, and Inno Setup 6.

## Prerequisites

- 64-bit Python 3.12, available through the Windows `py` launcher
- Inno Setup 6
- Git checkout of HawkEars
- Optional adjacent BriteKit checkout when building an unreleased BriteKit

No CUDA Toolkit is required on the build computer. The script installs the
official PyTorch CUDA 12.6 wheels and verifies the selected Torch runtime before
compilation.

## Build

From PowerShell at the repository root:

```powershell
.\packaging\windows\build.ps1
```

The build uses two parallel C compilation jobs by default. If that exceeds the
available memory, retry with one job:

```powershell
.\packaging\windows\build.ps1 -Jobs 1
```

For an unreleased local BriteKit:

```powershell
.\packaging\windows\build.ps1 -BriteKitPath ..\BriteKit
```

The standalone directory is written to
`packaging\windows\build\HawkEars.dist`. The installer is written to
`packaging\windows\build\installer`. The exact resolved environment is captured
as `build\requirements-windows-cu126.txt`; after the first validated build, that
file should be reviewed and promoted to the release build lock.

Use `-SkipInstaller` to stop after the standalone build. To compile only the
installer:

```powershell
.\packaging\windows\build-installer.ps1 -AppVersion 2.3.0b1
```

## BirdCODE and model files

The launcher directory supplies a Windows-only subset of the Earth Species
Project loader from `sound-event-detection 0.1.0+hawkears.1`. It implements
the two entry points BriteKit uses for the local AudioProtoPNet checkpoint.
It reuses PyTorch and torchaudio for ConvNeXt and the detector. The only
additional audio dependency is resampy with its Kaiser best filter.
The CLI continues to use the full optional loader. When changing BirdCODE
versions, compare regional and global scores with the CLI on the same audio.

The build checks installed HawkEars data before compilation and scans
`HawkEars.dist` after compilation. The installer script repeats the scan
before running Inno Setup, including for installer-only builds. The checks
reject checkpoint directories, model file types, and weights inside ZIP
bundles. Keep all model downloads in the user data directory.

The packaged smoke test generates a temporary small checkpoint, runs both
BirdCODE scopes on resampled audio, and compares their scores. It needs no
model download. For release testing, download BirdCODE through Setup and
run the sample recording in both scopes with caching disabled.

## Validation order

Windows model downloads use `truststore` and Windows native certificate-chain
validation. The standalone build explicitly includes this dependency, and its
smoke test constructs a verifying TLS context. Rebuild the application as well
as the installer when updating this download behavior.

If setup reports `CERTIFICATE_VERIFY_FAILED`, retry the rebuilt application on
the affected Windows machine. Windows must trust the download server's chain,
including any organization-managed HTTPS inspection certificate. Never disable
certificate verification to work around this error. The packaging smoke test
does not perform a network download, so first-run setup remains a required check.

1. Run `HawkEars.exe` directly from `HawkEars.dist`.
2. Complete first-run setup in a new data directory. Confirm that
   `data/models.json` lists `main`, `low_band` and `songs_only`.
3. With CUDA, create a Canada / Northern USA project and select Common
   Yellowthroat. Analyze the bundled sample with **Songs only** enabled and
   caching disabled so the model runs.
4. Force CPU use and repeat with caching disabled to exercise the ONNX model.
   Then enable caching and repeat twice to check reuse.
5. Build and install with Inno Setup.
6. Verify Start menu and optional desktop shortcuts.
7. Double-click a `.hawkears` project.
8. Upgrade over the same AppId and confirm projects and model data remain.
9. Uninstall and confirm user projects and downloaded models remain.

The application and installer must be Authenticode-signed before a public
release. Signing commands are intentionally not embedded until the certificate
and secret-storage approach are selected.
