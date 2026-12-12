import torch
from torch.utils.data import Subset
from time import perf_counter

from data.mnist import minibatch_loader
from model.cnn import MNIST_CNN
from training.train import train, evaluate
from data.experiment_inputs import client_loader, load_inputs, prepare_inputs
from util.plateau import detect_plateaus, format_plateaus
from util.seed import set_seed
from util.run_results import save_round
from util.round_metrics import RoundMetrics, collect_round_metrics, format_round_metrics
from copy import deepcopy
from training.fedavg import fed_avg


class FLExperiment:
    def __init__(self, config, train_dataset, test_dataset, device):
        self.config = config
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.device = device

    def run(self, run_id=0, *, manifest=None, checkpoints=None, progress=None):
        if manifest is None:
            seeds = getattr(self.config, "SEEDS", None)
            seed = seeds[run_id] if seeds is not None else self.config.SEED + run_id
            manifest = prepare_inputs(self.config, seed, self.train_dataset)
        inputs = load_inputs(manifest, len(self.train_dataset))
        plan = inputs.plan
        set_seed(plan["seed"])
        clients = [(i, Subset(self.train_dataset, ids)) for i, ids in enumerate(inputs.client_indices) if ids]
        sample_counts = [len(subset) for _, subset in clients]
        model = MNIST_CNN().to(self.device)
        model.load_state_dict(inputs.initial_state)
        optimizer_options = plan["optimizer"].copy()
        if optimizer_options.pop("name") != "Adam":
            raise ValueError("This reference implements Adam.")
        test_loader = minibatch_loader(self.test_dataset, batch_size=plan["batch_size"])
        validation_loader = minibatch_loader(
            Subset(self.train_dataset, inputs.validation_indices), batch_size=plan["batch_size"]
        )

        accuracy_list = []
        loss_list = []
        round_metrics = []
        elapsed_times = []

        total_start = perf_counter()
        for round_index in range(plan["rounds"]):
            with RoundMetrics(self.device) as measurement:
                client_weights = []
                for client_id, client_data in clients:
                    local_model = deepcopy(model)
                    local_optimizer = torch.optim.Adam(local_model.parameters(), **optimizer_options)
                    with measurement.phase("train_time"):
                        for epoch in range(plan["local_epochs"]):
                            loader = client_loader(client_data, plan["batch_size"], plan["seed"],
                                                   round_index, client_id, epoch)
                            train(local_model, loader, local_optimizer, self.device)

                    client_weights.append(local_model.state_dict())

                with measurement.phase("aggregation_time"):
                    avg_weights = fed_avg(client_weights, sample_counts)
                    model.load_state_dict(avg_weights)

                with measurement.phase("evaluation_time"):
                    acc, loss = evaluate(model, validation_loader, self.device)

            elapsed_times.append(perf_counter() - total_start)
            metrics = measurement.report()
            round_metrics.append(metrics)
            accuracy_list.append(acc)
            loss_list.append(loss)
            save_round(progress, round_index + 1, acc, loss, metrics)
            if checkpoints is not None:
                torch.save(model.state_dict(), checkpoints / f"reference-{round_index+1}.pt")

            print(f"Seed {plan['seed']} | Round {round_index+1} | "
                  f"Val Acc: {acc:.4f} | Val Loss: {loss:.4f} | "
                  f"{format_round_metrics(metrics)}")

        total_time = perf_counter() - total_start
        plateaus = detect_plateaus(
            loss_list, elapsed_times, plan["plateau_thresholds"]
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
