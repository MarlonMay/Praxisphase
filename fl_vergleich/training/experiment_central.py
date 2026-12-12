import torch
from torch.utils.data import DataLoader
from time import perf_counter

from model.cnn import MNIST_CNN
from training.train import train, evaluate
from data.mnist import iid_partition
from util.seed import set_seed
from util.round_metrics import RoundMetrics, collect_round_metrics, format_round_metrics


class CExperiment:
    def __init__(self, config, train_dataset, test_dataset, device):
        self.config = config
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.device = device

    def run(self, run_id=0):
        set_seed(self.config.SEED + run_id)

        clients = iid_partition(self.train_dataset, self.config.NUM_CLIENTS)

        model = MNIST_CNN().to(self.device)
        #change later for to sdg instead of adam
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.LEARNING_RATE
            #momentum = config.MOMENTUM
        )

        test_loader = DataLoader(self.test_dataset, batch_size=self.config.BATCH_SIZE)

        accuracy_list = []
        loss_list = []
        round_metrics = []

        total_start = perf_counter()
        #change later for actual number of rounds
        for round in range(self.config.ROUNDS):
            with RoundMetrics(self.device) as measurement:
                for client_data in clients:
                    loader = DataLoader(
                        client_data,
                        batch_size=self.config.BATCH_SIZE,
                        shuffle=True
                    )
                    with measurement.phase("train_time"):
                        for _ in range(self.config.LOCAL_EPOCHS):
                            train(model, loader, optimizer, self.device)

                with measurement.phase("evaluation_time"):
                    acc, loss = evaluate(model, test_loader, self.device)

            metrics = measurement.report()
            round_metrics.append(metrics)
            accuracy_list.append(acc)
            loss_list.append(loss)

            print(f"Run {run_id+1} | Round {round+1} | "
                  f"Acc: {acc:.4f} | Loss: {loss:.4f} | "
                  f"{format_round_metrics(metrics)}")

        total_time = perf_counter() - total_start

        return {
            "accuracy": accuracy_list,
            "loss": loss_list,
            **collect_round_metrics(round_metrics),
            "total_time": total_time
        }
