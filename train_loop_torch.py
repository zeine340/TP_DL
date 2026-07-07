import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from part3_cnn_torch import CNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()

loader = DataLoader(
    datasets.MNIST(".", train=True, download=True,
                   transform=transforms.ToTensor()),
    batch_size=64, shuffle=True
)

model.train()
for x, y in loader:
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()
    out = model(x)
    loss = criterion(out, y)
    loss.backward()
    optimizer.step()

print("Torch training step completed")