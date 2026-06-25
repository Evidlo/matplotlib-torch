# matplotlib-torch

Transparently pass PyTorch tensors (CPU, CUDA, MPS, with/without grad) to
matplotlib. Avoid `.detach().cpu().numpy()` boilerplate.

```python
import matplotlib_torch
matplotlib_torch.activate()

import matplotlib.pyplot as plt
import torch

plt.plot(torch.tensor([1., 2., 3.], device='cuda'))   # just works
```

NOTE: this project was entirely LLM-generated

## Install

    pip install matplotlib-torch