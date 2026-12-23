import torch
import torchvision
import numpy as np
import pandas as pd
import plotly.express as px
import torch.nn as nn

from torchvision.transforms import v2
from architecture import Netwrok
from load_dataset import load_test, load_train

transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    #v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_datas = load_train(torchvision.datasets.MNIST, transform, 16)
test_loader = load_test(torchvision.datasets.MNIST, transform, 16)

def extract_embeddings(network, loader, step):
    network.eval()
    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for p, (images, labels) in enumerate(loader):
            if p >= 1024:
                break
            emb, _ = network(images, return_embedding=True)
            all_embeddings.append(emb.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    # Combine batches into (N, 3) and (N,) arrays
    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    
    return pd.DataFrame({
        'x': embeddings[:, 0],
        'y': embeddings[:, 1],
        'z': embeddings[:, 2],
        'digit': labels.astype(str),  # Discrete colors in Plotly
        'step': step,
        'id': np.arange(len(labels)),
    })

epoch = 4
frames = []
network = Netwrok()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

g_steps = 0

for i in range(epoch):
    print(f"Generating Epoch {i}...")
    network.train()

    for n, data in enumerate(train_datas):
        image, label = data

        optimizer.zero_grad()

        model_output = network(image)

        model_loss = criterion(model_output, label)
        model_loss.backward()
        optimizer.step()
        
        if g_steps % 250 == 0:
            print(g_steps)
            frames.append(extract_embeddings(network, test_loader, g_steps))

        g_steps += 1

all_dataframes = pd.concat(frames, ignore_index=True)

x_range = [all_dataframes['x'].min() - 5, all_dataframes['x'].max() + 5]
y_range = [all_dataframes['y'].min() - 5, all_dataframes['y'].max() + 5]
z_range = [all_dataframes['z'].min() - 5, all_dataframes['z'].max() + 5]

fig = px.scatter_3d(
    all_dataframes,
    x='x', y='y', z='z',
    color='digit',
    animation_frame='step',
    animation_group='id',
    range_x=x_range,
    range_y=y_range,
    range_z=z_range,
    opacity=1
)

fig.update_layout(
    uirevision='constant',
    scene=dict(
        xaxis=dict(range=x_range, autorange=False),
        yaxis=dict(range=y_range, autorange=False),
        zaxis=dict(range=z_range, autorange=False),
        aspectmode='cube',  # prevents the 3D bounding box from warping per frame
    ),
)

fig.update_traces(marker=dict(size=3))
fig.show()