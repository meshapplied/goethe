# Fake NVML test helper

A tiny fake `libnvidia-ml.so.1` and `nvidia-smi` for running the gateway and
hardware test suites on a machine with no GPU. The product calls NVML
directly even for the stub engine path, so without this the whole stage5
gateway suite (and anything that loads a model) cannot run in CI or a
GPU-less sandbox.

Build the shared library once per sandbox:

    gcc -shared -fPIC -o libnvidia-ml.so.1 fake_nvml.c

Then, for any test run:

    export LD_LIBRARY_PATH=/path/to/this/dir:$LD_LIBRARY_PATH
    export PATH=/path/to/this/dir:$PATH   # if fake_nvidia_smi.py is symlinked to nvidia-smi
    export GOETHE_TEST_GPUS=0

Reports one fake GPU (index 0) with 80 GiB free, a Hopper (9.0) compute
capability, and no compute processes, which is enough budget and capability
for a stub-engine load. Not a real driver: never point production code at
it, and never ship it in a release artifact.
