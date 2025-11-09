import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FeedForwardNet(nn.Module):
    def __init__(self, input_size=28*28, n_hidden_layers=1, hidden_units=128, dropout=0.2, n_classes=10):
        super().__init__()
        layers = []
        in_dim = input_size
        for i in range(n_hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_units))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_units
        layers.append(nn.Linear(in_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


class SimpleCNN(nn.Module):
    def __init__(self, n_conv_layers=1, filters_per_layer=32, kernel_size=3, dropout=0.2, n_classes=10):
        super().__init__()
        layers = []
        in_ch = 1
        for i in range(n_conv_layers):
            layers.append(nn.Conv2d(in_ch, filters_per_layer, kernel_size=kernel_size, padding=kernel_size//2))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2))
            in_ch = filters_per_layer
        self.conv = nn.Sequential(*layers)
        # determine flattened size for a 28x28 input
        dummy = torch.zeros(1,1,28,28)
        with torch.no_grad():
            out = self.conv(dummy)
        flat = out.view(1, -1).size(1)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(flat, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


def get_dataloaders(batch_size=64, subset_train=None, val_split=0.2, seed=42):
    set_seed(seed)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    if subset_train is not None and subset_train < len(train_dataset):
        indices = list(range(subset_train))
        train_dataset = Subset(train_dataset, indices)

    val_len = int(len(train_dataset) * val_split)
    train_len = len(train_dataset) - val_len
    train_subset, val_subset = random_split(train_dataset, [train_len, val_len], generator=torch.Generator().manual_seed(seed))

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total = 0
    correct = 0
    loss_fn = nn.CrossEntropyLoss()
    running_loss = 0.0
    for xb, yb in dataloader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)
        preds = out.argmax(dim=1)
        total += yb.size(0)
        correct += (preds == yb).sum().item()
    return running_loss/total, correct/total


def evaluate(model, dataloader, device):
    model.eval()
    total = 0
    correct = 0
    loss_fn = nn.CrossEntropyLoss(reduction='sum')
    running_loss = 0.0
    with torch.no_grad():
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            running_loss += loss_fn(out, yb).item()
            preds = out.argmax(dim=1)
            total += yb.size(0)
            correct += (preds == yb).sum().item()
    return running_loss/total, correct/total


def build_optimizer(model, optimizer_idx, lr):
    if optimizer_idx == 0:
        return torch.optim.SGD(model.parameters(), lr=lr)
    else:
        return torch.optim.Adam(model.parameters(), lr=lr)
