import torch
from torch.utils.data import DataLoader
from time import perf_counter

from model.cnn import MNIST_CNN
from training.train import train, evaluate
from data.mnist import dirichlet_partition, iid_partition
from util.seed import set_seed
from util.round_metrics import RoundMetrics, collect_round_metrics, format_round_metrics
from copy import deepcopy
from training.fedavg import fed_avg


class FLExperiment:
    def __init__(self, config, train_dataset, test_dataset, device):
        self.config = config
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.device = device

    def run(self, run_id=0):
        set_seed(self.config.SEED + run_id)

        partition_type = getattr(self.config, "PARTITION_TYPE", "iid")
        if partition_type == "iid":
            clients = iid_partition(self.train_dataset, self.config.NUM_CLIENTS)
        elif partition_type == "dirichlet":
            clients = dirichlet_partition(
                self.train_dataset, self.config.NUM_CLIENTS, self.config.DIRICHLET_ALPHA
            )
        else:
            raise ValueError(f"Unknown partition type: {partition_type!r}.")

        clients = [client for client in clients if len(client) > 0]
        if not clients:
            raise ValueError("FedAvg needs at least one nonempty client.")
        sample_counts = [len(client) for client in clients]

        model = MNIST_CNN().to(self.device)

        # 🔍 Check: Kein globaler Optimizer vorhanden
        if hasattr(self, "optimizer"):
            print("❌ ERROR: Globaler Optimizer existiert!")

        test_loader = DataLoader(self.test_dataset, batch_size=self.config.BATCH_SIZE)

        accuracy_list = []
        loss_list = []
        round_metrics = []

        total_start = perf_counter()
                #change later for actual number of rounds

        for round in range(self.config.ROUNDS):
            with RoundMetrics(self.device) as measurement:
                # 🔍 Reset Check
                client_weights = []
                if len(client_weights) != 0:
                    print("❌ ERROR: client_weights wurde nicht korrekt zurückgesetzt!")

                for client_data in clients:
                    # 🔍 deepcopy Check
                    local_model = deepcopy(model)
                    if id(local_model) == id(model):
                        print("❌ ERROR: deepcopy funktioniert nicht!")

                    local_optimizer = torch.optim.Adam(
                        local_model.parameters(),
                        lr=self.config.LEARNING_RATE
                    )

                    loader = DataLoader(
                        client_data,
                        batch_size=self.config.BATCH_SIZE,
                        shuffle=True
                    )
                    with measurement.phase("train_time"):
                        for _ in range(self.config.LOCAL_EPOCHS):
                            train(local_model, loader, local_optimizer, self.device)

                    client_weights.append(local_model.state_dict())

                with measurement.phase("aggregation_time"):
                    avg_weights = fed_avg(client_weights, sample_counts)
                    model.load_state_dict(avg_weights)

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
