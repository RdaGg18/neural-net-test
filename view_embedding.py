from architecture import Netwrok
from torchvision.transforms import v2

import torch
import torchvision
import numpy as np
import argparse

import plotly.express as px

transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    #v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

testing_dataset = torchvision.datasets.MNIST(
    root='./datasets',
    train=False,
    download=True,
    transform=transform
)

test_loader = torch.utils.data.DataLoader(
    testing_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

parser = argparse.ArgumentParser(description="LARP V1.0")
parser.add_argument(
    "--path", type=str, help="Model Path"
)

args = parser.parse_args()

print(args.path)

net = Netwrok()
net.load_state_dict(torch.load(args.path, weights_only=True))
net.eval()

def extract_embeddings(network, loader):
    network.eval()
    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            emb, _ = network(images, return_embedding=True)
            all_embeddings.append(emb.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    # Combine batches into (N, 3) and (N,) arrays
    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return embeddings, labels


embeddings, labels = extract_embeddings(net, test_loader)

fig = px.scatter_3d(
    x=embeddings[:, 0],
    y=embeddings[:, 1],
    z=embeddings[:, 2],
    color=labels.astype(str),
)

fig.update_traces(marker=dict(size=4))
fig.show()

fig.write_html(f"{str(args.path).removesuffix('.pt')}.html")