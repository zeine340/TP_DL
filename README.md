# TP3 – Ingénierie Deep Learning
PyTorch vs TensorFlow

at the time of development of this project tensorflow only supports 
up to python 3.12

Please make sure that you have a compatible python version





## Execution
```
pip install -r requirements.txt
python env_check.py
python part1_tensors.py
python part2_autograd.py
```

## Description
Part 1: Tensor creation, NumPy interop, reshaping
Part 2: Automatic differentiation (Rosenbrock)
Part 3: CNN from scratch (MNIST)
Part 4: Manual training loops
Part 5: Device management (CPU/GPU)

# Hardware
CPU or GPU (CUDA / MPS if available)

## Question de reflexion 
 Pourquoi l’exécution d’une conversion de tenseur GPU vers une table
NumPy génère-t-elle une erreur sous PyTorch si l’on n’appelle pas préalablement .cpu()? Quel
est le comportement équivalent sous TensorFlow?

*PyTorch tensors on GPU must be moved to CPU before NumPy conversion:
tensor.cpu().numpy()

TensorFlow performs this transfer automatically.*


  
