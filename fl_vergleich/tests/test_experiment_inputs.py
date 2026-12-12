import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from config import get_config
from data.experiment_inputs import client_loader, load_inputs, prepare_inputs
from data.mnist import PreparedMNIST, dirichlet_partition, iid_partition, minibatch_loader, split_train_validation


class SharedInputTests(unittest.TestCase):
    def test_prepared_batches_match_image_transforms_and_existing_samplers(self):
        pixels = torch.arange(37 * 28 * 28).to(torch.uint8).reshape(37, 28, 28)
        labels = torch.arange(37) % 10
        prepared = PreparedMNIST(SimpleNamespace(data=pixels, targets=labels))
        old_transform = transforms.Compose([transforms.ToPILImage(), transforms.ToTensor(),
                                            transforms.Normalize((0.1307,), (0.3081,))])
        samples = [(old_transform(image), label) for image, label in zip(pixels, labels)]
        for dataset, reference in [(prepared, samples),
                                   (Subset(Subset(prepared, list(range(36, -1, -1))), np.arange(2, 35)),
                                    samples[::-1][2:35])]:
            order = np.random.Generator(np.random.PCG64([43, 3, 1, 0])).permutation(len(dataset)).tolist()
            loaders = [
                (minibatch_loader(dataset, 8), DataLoader(reference, batch_size=8)),
                (client_loader(dataset, 8, 43, 3, 1, 0), DataLoader(reference, batch_size=8, sampler=order)),
                (minibatch_loader(dataset, 8, shuffle=True), DataLoader(reference, batch_size=8, shuffle=True)),
            ]
            for new, old in loaders:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(42)
                    expected = list(old)
                    torch.manual_seed(42)
                    actual = list(new)
                self.assertEqual(len(actual), len(expected))
                for (images, targets), (old_images, old_targets) in zip(actual, expected):
                    self.assertTrue(torch.equal(images, old_images))
                    self.assertTrue(torch.equal(targets, old_targets))

    def test_partitions_use_original_indices_and_share_weights_and_holdout(self):
        dataset = range(250)
        train, validation = split_train_validation(dataset, 0.1, 42)
        with TemporaryDirectory() as root:
            files = {}
            for split in ("iid", "dirichlet"):
                config = get_config(split=split, seeds=(71,))
                path = prepare_inputs(config, 71, dataset, root)
                inputs = load_inputs(path, len(dataset))
                files[split] = inputs.plan["files"]
                rng = np.random.RandomState(71)
                if split == "iid":
                    clients = iid_partition(train, config.NUM_CLIENTS, rng)
                else:
                    clients = dirichlet_partition(train, config.NUM_CLIENTS, config.DIRICHLET_ALPHA, rng)
                self.assertEqual(inputs.client_indices, [train.indices[c.indices].tolist() for c in clients])
                self.assertEqual(inputs.validation_indices, validation.indices.tolist())

                config.ROUNDS += 1
                longer_run = prepare_inputs(config, 71, dataset, root)
                self.assertNotEqual(path, longer_run)
                self.assertEqual(load_inputs(longer_run, len(dataset)).plan["files"], files[split])
            self.assertEqual(files["iid"]["weights"], files["dirichlet"]["weights"])
            self.assertEqual(files["iid"]["validation"], files["dirichlet"]["validation"])

    def test_modified_input_is_detected_before_training(self):
        dataset = range(50)
        with TemporaryDirectory() as root:
            path = prepare_inputs(get_config(), 42, dataset, Path(root))
            plan = json.loads(path.read_bytes())
            (path.parent / plan["files"]["partition"]["path"]).write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_inputs(path, len(dataset))
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                prepare_inputs(get_config(), 42, dataset, Path(root))

    def test_shuffle_replays_independently_of_other_clients(self):
        dataset = range(64)
        def order(client, epoch):
            return torch.cat(list(client_loader(dataset, 8, 42, 0, client, epoch))).tolist()

        first = order(0, 0)
        self.assertNotEqual(first, order(1, 0))
        self.assertNotEqual(first, order(0, 1))
        self.assertEqual(first, order(0, 0))
        self.assertEqual(sorted(first), list(dataset))
