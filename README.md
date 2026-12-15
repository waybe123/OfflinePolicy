# OfflinePolicy

Policy evaluation arena · Local research preview

![Application Screenshot](docs/images/screenshot.png)

## Windows quick start
From the project directory in a Python 3.12 environment

```powershell
python -m pip install .
offlinepolicy benchmark
offlinepolicy gui
```

Open http://127.0.0.1:8765. Use a dedicated working directory. Runs replace demo outputs there. Input fields accept JSON values.

## SDK and commands

`import offlinepolicy as lab` then `lab.run(**lab.defaults)`. Each command accepts keyword arguments via `--config` as a JSON object. Run benchmark first.

- `offlinepolicy collect` calls `lab.collect(samples=2400, quality=0.5)`
- `offlinepolicy train` calls `lab.run(**params) -> dict`
- `offlinepolicy inspect` calls `lab.inspect()`
- `offlinepolicy evaluate` calls `lab.inspect()`
- `offlinepolicy replay` calls `lab.replay()`
- `offlinepolicy compare` calls `lab.inspect()`

## Experiment and limitations
CartPole only. Quality is the probability of using a pole angle and velocity controller. Fixed transition prefixes may end mid-episode. Evaluation uses seeds 500 through 509. Success means 475 steps. Bars scaled to 500. No continuous actions or calibrated uncertainty. Replay returns recorded states.

## Install the preview wheel

    python -m pip install https://raw.githubusercontent.com/waybe123/OfflinePolicy/main/dist/offlinepolicy-0.1.0-py3-none-any.whl

## Verification

The included report.json records a local Windows run. Time includes setup and output writing. GPU memory measures peak PyTorch allocations. Training uses CPU. Device comparisons cover inference where available. For core tests install pytest and run python -m pytest tests. For the separate Windows UI test install playwright and Edge, then run python -m pytest smoke_test.py with the package installed and port 8765 free. The GUI runs the bundled experiment and exports its JSON. Detailed workflows use the SDK.

