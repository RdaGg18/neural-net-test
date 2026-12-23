from torch.utils.data import DataLoader

def load_train(dataset, transform, batch_size):
    _dataset = dataset(
        root='./datasets',
        train=True,
        download=True,
        transform=transform
    )

    loader = DataLoader(
        _dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    return loader

def load_test(dataset, transform, batch_size):
    _dataset = dataset(
        root='./datasets',
        train=False,
        download=True,
        transform=transform
    )

    loader = DataLoader(
        _dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return loader