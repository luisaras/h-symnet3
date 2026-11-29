
# h-SymNet3.0

Code for SymNet3.0: Exploiting Long-Range Influences in Learning Generalized Neural Policies for Relational MDPs, UAI 2023([link](https://openreview.net/forum?id=sWzgZUmJich))



## Instructions

### For WSL:
Enter env:
```
podman -v /mnt:/mnt symnet-env $1
```


Enter, run, and exit env:
```
podman run --rm --env-host --userns=keep-id -v /mnt:/mnt -w $(pwd) --device "nvidia.com/gpu=all" symnet-env $1
```

### For Linux:
```
podman --env-host --userns=keep-id -v $HOME:$HOME -w $(pwd) --device "/dev/nvidia0" --device "/dev/nvidiactl" --device "/dev/nvidia-uvm" -v "/usr/lib/x86_64-linux-gnu/nvidia:/host-nvidia:ro" --env "LD_LIBRARY_PATH=/host-nvidia" symnet-env
```