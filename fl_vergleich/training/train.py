import torch
import torch.nn as nn
from util.gpu_metrics import cuda_optimizer_step, sample_allocations

def train(model, dataloader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0

    for data, target in dataloader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        if data.is_cuda:
            sample_allocations()
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if data.is_cuda:
            cuda_optimizer_step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    loss_total = 0

    criterion = nn.CrossEntropyLoss(reduction="sum")

    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)

            output = model(data)
            loss = criterion(output, target)

            loss_total += loss.item()

            preds = output.argmax(dim=1)
            correct += (preds == target).sum().item()
            total += target.size(0)

    accuracy = correct / total
    loss = loss_total / total

    return accuracy, loss
