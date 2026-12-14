# Using AirSim

SkyTether can read the front camera of a multirotor in
[Microsoft AirSim](https://github.com/microsoft/AirSim). It only reads images. To fly
an ArduPilot drone, see [Flying](flying.md).

AirSim is no longer maintained, and its Python client depends on packages that do not work on
recent Python versions. Use **Python 3.8** for this source:

```sh
conda create -n skytether-sim python=3.8
conda activate skytether-sim
pip install numpy msgpack-rpc-python setuptools wheel
pip install --no-build-isolation airsim
pip install -e .
```

The first `pip install` has to come first: AirSim's setup script imports those packages.

Start the simulator with a multirotor, then run:

```sh
skytether run --source airsim
```

## Status

The AirSim client installs and the image conversion is covered by tests with a simulated client.
This version has not been flown in the simulator itself. If you try it, please
[open an issue](https://github.com/ahmad3a4/skytether/issues) with what you find.
