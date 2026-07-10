# TP3 – Ingénierie Deep Learning
PyTorch vs TensorFlow

at the time of development of this project tensorflow only supports 
up to python 3.12

Please make sure that you have a compatible python version


## Structure of the System
```
TP3-DL
├── .git
├── .gitignore
├── .vscode
├── MNIST
│   └── raw
│       ├── t10k-images-idx3-ubyte
│       ├── t10k-images-idx3-ubyte.gz
│       ├── t10k-labels-idx1-ubyte
│       ├── t10k-labels-idx1-ubyte.gz
│       ├── train-images-idx3-ubyte
│       ├── train-images-idx3-ubyte.gz
│       ├── train-labels-idx1-ubyte
│       └── train-labels-idx1-ubyte.gz
├── README.md
├── __pycache__
├── device_management.py
├── env_check.py
├── part1_tensors.py
├── part2_autograd.py
├── part3_cnn_tf.py
├── part3_cnn_torch.py
├── requirements.txt
├── train_loop_tf.py
└── train_loop_torch.py
```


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

PyTorch tensors on GPU must be moved to CPU before NumPy conversion:
tensor.cpu().numpy()

TensorFlow performs this transfer automatically.
  
