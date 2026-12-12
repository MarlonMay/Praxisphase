import matplotlib.pyplot as plt
import numpy as np


class FLPlotter:
    def __init__(self):
        self.results = {}

    def add_run(self, framework_name, accuracy_list, loss_list, round_times=None, memory=None):

        if framework_name not in self.results:
            self.results[framework_name] = {
                "accuracy": [],
                "loss": [],
                "round_time": [],
                "memory": []
            }

        self.results[framework_name]["accuracy"].append(accuracy_list)
        self.results[framework_name]["loss"].append(loss_list)

        if round_times is not None:
            self.results[framework_name]["round_time"].append(round_times)

        if memory is not None:
            self.results[framework_name]["memory"].append(memory)

    def _compute_stats(self, runs):
        """
        Berechnet Mean + Std über mehrere Runs
        """
        runs = np.array(runs)
        mean = np.mean(runs, axis=0)
        std = np.std(runs, axis=0)
        return mean, std

    def plot_accuracy(self):
        plt.figure()

        for framework, data in self.results.items():
            mean, std = self._compute_stats(data["accuracy"])
            rounds = range(1, len(mean) + 1)

            plt.plot(rounds, mean, label=framework)
            plt.fill_between(
                rounds,
                mean - std,
                mean + std,
                alpha=0.2
            )

        plt.xlabel("Rounds")
        plt.ylabel("Accuracy")
        plt.title("Validation Accuracy vs Rounds")
        plt.legend()
        plt.grid()

        plt.show()

    def plot_loss(self):
        plt.figure()

        for framework, data in self.results.items():
            mean, std = self._compute_stats(data["loss"])
            rounds = range(1, len(mean) + 1)

            plt.plot(rounds, mean, label=framework)
            plt.fill_between(
                rounds,
                mean - std,
                mean + std,
                alpha=0.2
            )

        plt.xlabel("Rounds")
        plt.ylabel("Loss")
        plt.title("Validation Loss vs Rounds")
        plt.legend()
        plt.grid()

        plt.show()

        

    def save_plots(self, prefix="plot"):
        """
        Speichert beide Plots als PNG
        """
        self.plot_accuracy()
        plt.savefig(f"{prefix}_accuracy.png")

        self.plot_loss()
        plt.savefig(f"{prefix}_loss.png")

    def plot_training_time(self):
        plt.figure()

        for framework, data in self.results.items():
            times = data.get("round_time", [])
            if len(times) == 0:
                continue

            mean, std = self._compute_stats(times)
            rounds = range(1, len(mean) + 1)

            plt.plot(rounds, mean, label=framework)

        plt.xlabel("Rounds")
        plt.ylabel("Time (s)")
        plt.title("End-to-End Time per Round")
        plt.legend()
        plt.grid()
        plt.show()


    def plot_memory_usage(self):
        plt.figure()

        for framework, data in self.results.items():
            mem = data.get("memory", [])
            if len(mem) == 0:
                continue

            mean, std = self._compute_stats(mem)
            rounds = range(1, len(mean) + 1)

            plt.plot(rounds, mean, label=framework)

        plt.xlabel("Rounds")
        plt.ylabel("Resident memory (MiB)")
        plt.title("Sampled Peak RAM per Round")
        plt.legend()
        plt.grid()
        plt.show()
