import torch

def test(network, test_dataset):
    correct = total = 0
    network.eval()

    with torch.no_grad():
        for data in test_dataset:
            images, labels = data

            outputs = network(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    network.train()
    return correct / total

def train(dataset, epoch, optimizer, loss_function, architechture, learning_rate: float=1e-3, print_loss=False, testing_dataset=None):
    network = architechture()
    network.train()

    criterion = loss_function()
    optimizer = optimizer(network.parameters(), lr=learning_rate)

    for e in range(epoch):
        running_loss = 0.0
        total = correct = 0

        for i, data in enumerate(dataset):
            image, label = data

            optimizer.zero_grad()

            model_output = network(image)

            _, predicted = torch.max(model_output, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

            model_loss = criterion(model_output, label)
            model_loss.backward()
            optimizer.step()

            running_loss += model_loss.item()

            if not print_loss:
                continue
            
            if i % int(len(dataset) / 4) == int(len(dataset) / 4) - 1:
                print(f'[{e + 1}, {i + 1:5d}] loss: {running_loss / 500:.3f} Accuracy: {correct / total * 100:.2f}%')
                total = correct = 0
                running_loss = 0.0

        if testing_dataset is not None and print_loss:
            print(f'[{e + 1}] Test Accuracy: {test(network, testing_dataset) * 100:.2f}%')

    return network