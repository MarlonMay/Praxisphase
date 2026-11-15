import torch
from data.mnist import load_mnist
from training.experiment_central import CExperiment
from training.experiment_fedavg import FLExperiment
from util.plotter import FLPlotter
import config


def main():
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")

    train_dataset, test_dataset = load_mnist()

    #add in run range later to train central without fl
    cexperiment = CExperiment(config, train_dataset, test_dataset, device)
    flexperiment = FLExperiment(config, train_dataset, test_dataset, device)

    plotter = FLPlotter()
    #change later for actual number of runs
    NUM_RUNS = 2

    for run in range(NUM_RUNS):
        print(f"\n===== RUN {run+1} =====")

        # 🔵 CENTRAL
        print("central")
        c_results = cexperiment.run(run)
        plotter.add_run(
           "Central",
            c_results["accuracy"],
            c_results["loss"],
            c_results["round_time"],
            c_results["memory"]
        )

        # 🟢 FEDAVG
        print("fedavg")
        fl_results = flexperiment.run(run)
        plotter.add_run(
            "FedAvg",
            fl_results["accuracy"],
            fl_results["loss"],
            fl_results["round_time"],
            fl_results["memory"]
        )

    plotter.plot_accuracy()
    plotter.plot_loss()
    plotter.plot_training_time()
    plotter.plot_memory_usage()


if __name__ == "__main__":
    main()
