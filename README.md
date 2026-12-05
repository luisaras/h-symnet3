
# h-SymNet3.0

This is a version of SymNet3.0 using planning heuristics from SSiPP.

Includes code for SymNet3.0: Exploiting Long-Range Influences in Learning Generalized Neural Policies for Relational MDPs, UAI 2023([link](https://openreview.net/forum?id=sWzgZUmJich))

Linux only.

## Instalation

1. Install any version of Python 3.
2. If using Linux Subsystem for Windows (WSL), add env variable ``IS_WSL = true``.
3. Run ``./install.sh`` to setup virtual env ``symnet-env``.
4. Use script ``./prepare.py <domain> -s <setting>`` to generate and preprocess benchmark instances. Recommended domain ``navigation`` with setting ``debug`` for sanity test.

## Experiments

Use script ``./run.py`` to train and test models.

Optionally, use ``./generate_plots.py`` to create plots and tables to compare results. 

You can also edit ``supervised/my_config.py`` manually then run ``python -m supervised.train`` or ``python -m supervised.test`` from within the ``multi_train`` folder.  

If you need to run any additional script "$1" manually, use ``./run_pyscript $1`` (for Python modules) or one of the following commands:

### For WSL:

```
podman run --rm --env-host --userns=keep-id -v /mnt:/mnt -w $(pwd) --device "nvidia.com/gpu=all" symnet-env $1
```

### For native Linux:
```
podman --env-host --userns=keep-id -v $HOME:$HOME -w $(pwd) --device "/dev/nvidia0" --device "/dev/nvidiactl" --device "/dev/nvidia-uvm" -v "/usr/lib/x86_64-linux-gnu/nvidia:/host-nvidia:ro" --env "LD_LIBRARY_PATH=/host-nvidia" symnet-env
```
