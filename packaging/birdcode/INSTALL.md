# HawkEars CLI with BirdCODE

Extract the ZIP and open a terminal inside the folder containing the three
wheels and `requirements-birdcode.txt`. Use 64-bit Python 3.12 and an internet
connection for the remaining dependencies. Allow several GB of disk space.

On Windows, open Command Prompt and run

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

On macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

With the environment active, run

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements-birdcode.txt
python -m pip check
hawkears --version
```

Keep the environment and activate it again in each new terminal. Change to
your HawkEars working directory. Obtain the separate full dual-scope BirdCODE
model ZIP and its
matching `.zip.sha256` file. Keep them together and substitute your ZIP path below.
Use `--models both` if you also want the standard HawkEars models.

```sh
hawkears init --models birdcode --birdcode-archive "/path/to/birdcode-both-scopes.zip"
```

Initialization preserves existing settings and data. A repeat installation skips
verified model assets; `--force` reinstalls the selected models. The bundle
includes Canada/Northern USA and Global assets, with no later scope download
needed. Current HawkEars analysis uses Canada/Northern USA; Global analysis and
GUI selection will follow separately. Legacy regional model ZIPs are not full
installation bundles.

Put audio files in a folder called `recordings` and run

```sh
hawkears analyze recordings --model-mode bc -o results
```
