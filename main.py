from architecture import Netwrok
from train import train
from seed import set_seed
from load_dataset import load_test, load_train
from torchvision.transforms import v2

import torch
import torchvision
import torch.nn as nn
import torch.optim as optim

seed = 'leaky_sin_learned_2d'
save_path = './models/'

set_seed(seed)

def main():
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        #v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    batch_size = 64
    training_dataset = load_train(torchvision.datasets.MNIST, transform, batch_size)
    testing_dataset  = load_test(torchvision.datasets.MNIST, transform, batch_size)

    epoch_count = 12
    model = train(
        architechture=Netwrok, 
        dataset=training_dataset,
        epoch=epoch_count, 
        optimizer=optim.Adam, 
        loss_function=nn.CrossEntropyLoss, 
        print_loss=True, 
        testing_dataset=testing_dataset,
        learning_rate=1e-2
    )

    save = input("Save model (Y / N)? ").lower() == 'y'

    if save:
        torch.save(model.state_dict(), f"{save_path}/{seed}.pt")

if __name__ == '__main__':
    main()