import torch
from torch.utils.data import DataLoader
from time import perf_counter

from model.cnn import MNIST_CNN
from training.train import train, evaluate
from data.mnist import iid_partition, split_train_validation
from util.plateau import DEFAULT_THRESHOLDS, detect_plateaus, format_plateaus
from util.seed import set_seed
from util.run_results import save_round
from util.round_metrics import RoundMetrics, collect_round_metrics, format_round_metrics


class CExperiment:
    def __init__(self, config, train_dataset, test_dataset, device):
        self.config = config
        self.train_dataset, self.validation_dataset = split_train_validation(
            train_dataset,
            fraction=getattr(config, "VALIDATION_FRACTION", 0.10),
            seed=getattr(config, "VALIDATION_SEED", 42),
        )
        self.test_dataset = test_dataset
        self.device = device

    def run(self, run_id=0, *, seed=None, progress=None):
        if seed is None:
            seed = self.config.SEED + run_id
        set_seed(seed)

        clients = iid_partition(self.train_dataset, self.config.NUM_CLIENTS)

        model = MNIST_CNN().to(self.device)
        #change later for to sdg instead of adam
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.LEARNING_RATE, **getattr(self.config, "ADAM_OPTIONS", {})
        )

        test_loader = DataLoader(self.test_dataset, batch_size=self.config.BATCH_SIZE)
        validation_loader = DataLoader(
            self.validation_dataset, batch_size=self.config.BATCH_SIZE
        )

        accuracy_list = []
        loss_list = []
        round_metrics = []
        elapsed_times = []

        total_start = perf_counter()
        #change later for actual number of rounds
        for round in range(self.config.ROUNDS):
            with RoundMetrics(self.device) as measurement:
                for client_data in clients:
                    if len(client_data) == 0:
                        continue
                    loader = DataLoader(
                        client_data,
                        batch_size=self.config.BATCH_SIZE,
                        shuffle=True
                    )
                    with measurement.phase("train_time"):
                        for _ in range(self.config.LOCAL_EPOCHS):
                            train(model, loader, optimizer, self.device)

                with measurement.phase("evaluation_time"):
                    acc, loss = evaluate(model, validation_loader, self.device)

            elapsed_times.append(perf_counter() - total_start)
            metrics = measurement.report()
            round_metrics.append(metrics)
            accuracy_list.append(acc)
            loss_list.append(loss)
            save_round(progress, round + 1, acc, loss, metrics)

            print(f"Seed {seed} | Round {round+1} | "
                  f"Val Acc: {acc:.4f} | Val Loss: {loss:.4f} | "
                  f"{format_round_metrics(metrics)}")

        total_time = perf_counter() - total_start
        plateaus = detect_plateaus(
            loss_list, elapsed_times, getattr(self.config, "PLATEAU_THRESHOLDS", DEFAULT_THRESHOLDS)
        )
        test_accuracy, test_loss = evaluate(model, test_loader, self.device)
        print(format_plateaus(plateaus))
        print(f"Final test | Acc: {test_accuracy:.4f} | Loss: {test_loss:.4f}")

        return {
            "accuracy": accuracy_list,
            "loss": loss_list,
            "evaluation_split": "validation",
            "plateaus": plateaus,
            "test_accuracy": test_accuracy,
            "test_loss": test_loss,
            **collect_round_metrics(round_metrics),
            "total_time": total_time
        }
