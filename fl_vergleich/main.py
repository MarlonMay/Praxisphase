import torch
from data.mnist import load_mnist
from training.experiment import FLExperiment
from util.plotter import FLPlotter
import config


def main():
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")

    train_dataset, test_dataset = load_mnist()

    experiment = FLExperiment(config, train_dataset, test_dataset, device)

    plotter = FLPlotter()
    #change later for actual number of runs
    NUM_RUNS = 3

    for run in range(NUM_RUNS):
        print(f"\n===== RUN {run+1} =====")

        results = experiment.run(run)

        plotter.add_run(
            "Baseline",
            results["accuracy"],
            results["loss"],
            results["round_time"],
            results["memory"]
        )

    plotter.plot_accuracy()
    plotter.plot_loss()
    plotter.plot_training_time()
    plotter.plot_memory_usage()


if __name__ == "__main__":
    main()
