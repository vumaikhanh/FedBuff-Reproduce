"""Download CIFAR-10 once and cache it as data/cifar10.pt (uint8).
   python prepare_data.py
If the server has no internet: copy cifar10.pt from Google Drive
(MyDrive/fedbuff/data/cifar10.pt) into ./data/ instead."""
import os, torch
os.makedirs("data", exist_ok=True)
if os.path.exists("data/cifar10.pt"):
    print("data/cifar10.pt already there")
else:
    import torchvision
    tr = torchvision.datasets.CIFAR10("data", train=True, download=True)
    te = torchvision.datasets.CIFAR10("data", train=False, download=True)
    torch.save({"xtr": torch.from_numpy(tr.data), "ytr": torch.tensor(tr.targets),
                "xte": torch.from_numpy(te.data), "yte": torch.tensor(te.targets)}, "data/cifar10.pt")
d = torch.load("data/cifar10.pt")
print({k: tuple(v.shape) for k, v in d.items()})
