"""Semantic checks: data leakage, masks, recurrences, sharing, routing, learning."""

from copy import deepcopy
from dataclasses import replace
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from mixers import MIXERS, delta_scan, make_mixer
from model import ModelConfig, MoE, ToyGPT
from tasks import Facts, Links, TaskConfig


class ToyGPTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)

    def test_graph_answers_follow_exactly_the_requested_hops(self):
        task = Links(TaskConfig(symbols=16, max_hops=12))
        generator = torch.Generator().manual_seed(0)
        for hops in (1, 4, 12):
            inputs, targets = task.batch(64, generator, hops=hops)
            for row in range(64):
                edges = dict(zip(inputs["src"][row][inputs["valid"][row]].tolist(),
                                 inputs["dst"][row][inputs["valid"][row]].tolist()))
                node = inputs["query"][row].item()
                for _ in range(hops):
                    node = edges[node]
                self.assertNotIn(node, edges)
                self.assertEqual(node, targets[row].item())

    def test_fact_table_is_fixed_and_subjects_are_disjoint(self):
        config = TaskConfig(task="facts", symbols=16, facts=200, heldout=64, slots=3)
        task, other = Facts(config), Facts(config)
        torch.testing.assert_close(task.subjects, other.subjects)
        torch.testing.assert_close(task.answers, other.answers)
        seen = set(map(tuple, task.examples("seen")[0]["subject"].tolist()))
        unseen = set(map(tuple, task.examples("unseen")[0]["subject"].tolist()))
        self.assertEqual(len(seen), 200)
        self.assertEqual(len(unseen), 64)
        self.assertFalse(seen & unseen)

    def test_training_stream_is_independent_of_evaluation_and_model_rng(self):
        task = Links(TaskConfig(symbols=16))
        first, second = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
        expected, y1 = task.batch(12, first)
        torch.randn(500)
        task.batch(100, torch.Generator().manual_seed(99))
        actual, y2 = task.batch(12, second)
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key])
        torch.testing.assert_close(y1, y2)

    def test_set_protocol_is_invariant_to_edge_permutation(self):
        task_config = TaskConfig(symbols=16)
        config = ModelConfig(width=16, heads=2, layers=1, loops=3, causal=False)
        model = ToyGPT(config, task_config)
        inputs, _ = Links(task_config).batch(4, torch.Generator().manual_seed(2))
        permutation = torch.randperm(15)
        shuffled = {key: value[:, permutation] if key != "query" else value for key, value in inputs.items()}
        torch.testing.assert_close(model(inputs)[0], model(shuffled)[0], atol=2e-6, rtol=2e-5)

    def test_all_mixers_are_causal(self):
        config = ModelConfig(width=16, heads=2)
        x = torch.randn(2, 7, 16)
        modified = x.clone()
        modified[:, 4:] = torch.randn_like(modified[:, 4:]) * 10
        valid = torch.ones(2, 7, dtype=torch.bool)
        for kind in MIXERS:
            with self.subTest(kind=kind):
                mixer = make_mixer(kind, config)
                torch.testing.assert_close(mixer(x, valid)[:, :4], mixer(modified, valid)[:, :4])

    def test_padding_does_not_write_decay_or_consume_window(self):
        config = ModelConfig(width=16, heads=2, window=3)
        x = torch.randn(2, 5, 16)
        padded = torch.cat((x[:, :2], torch.randn(2, 2, 16) * 100, x[:, 2:]), dim=1)
        mask = torch.tensor([[True, True, False, False, True, True, True]]).expand(2, -1)
        for kind in MIXERS:
            with self.subTest(kind=kind):
                mixer = make_mixer(kind, config)
                actual = mixer(padded, mask)[:, [0, 1, 4, 5, 6]]
                expected = mixer(x, torch.ones(2, 5, dtype=torch.bool))
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_swa_has_a_finite_receptive_field(self):
        config = ModelConfig(width=16, heads=2, window=2)
        mixer = make_mixer("swa", config)
        x = torch.randn(2, 6, 16)
        modified = x.clone()
        modified[:, :4] += torch.randn_like(modified[:, :4]) * 10
        valid = torch.ones(2, 6, dtype=torch.bool)
        torch.testing.assert_close(mixer(x, valid)[:, -1], mixer(modified, valid)[:, -1])

    def test_delta_outputs_and_gradients_match_explicit_transition_matrices(self):
        # An independent matrix formulation checks all four variants, including
        # erase/write axis placement, scalar broadcasts and multiple edits.
        batch, length, heads, dim = 2, 4, 2, 3
        for decay_dim, gate_dim, rank in ((1, 1, 1), (dim, 1, 1), (dim, dim, 1), (1, 1, 2)):
            with self.subTest(decay_dim=decay_dim, gate_dim=gate_dim, rank=rank):
                q = torch.randn(batch, length, heads, dim, dtype=torch.double, requires_grad=True)
                k = torch.randn(batch, length, rank, heads, dim, dtype=torch.double, requires_grad=True)
                v = torch.randn_like(k, requires_grad=True)
                decay = torch.rand(batch, length, heads, decay_dim, dtype=torch.double, requires_grad=True)
                erase = torch.rand(batch, length, rank, heads, gate_dim, dtype=torch.double, requires_grad=True)
                write = torch.rand_like(erase, requires_grad=True)
                valid = torch.tensor([[True, False, True, True], [True, True, True, True]])
                actual = delta_scan(q, k, v, decay, erase, write, valid)
                state = torch.zeros(batch, heads, dim, dim, dtype=torch.double)
                outputs = []
                identity = torch.eye(dim, dtype=torch.double)
                for t in range(length):
                    old_state = state
                    state = torch.diag_embed(decay[:, t].expand(-1, -1, dim)) @ state
                    for r in range(rank):
                        key, value = k[:, t, r], v[:, t, r]
                        transition = identity - key[..., :, None] @ (erase[:, t, r] * key)[..., None, :]
                        state = transition @ state + key[..., :, None] @ (write[:, t, r] * value)[..., None, :]
                    state = torch.where(valid[:, t, None, None, None], state, old_state)
                    outputs.append((q[:, t, :, None, :] @ state).squeeze(-2) / dim**0.5)
                expected = torch.stack(outputs, dim=1)
                torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
                leaves = (q, k, v, decay, erase, write)
                actual_grad = torch.autograd.grad(actual.square().sum(), leaves)
                expected_grad = torch.autograd.grad(expected.square().sum(), leaves)
                for left, right in zip(actual_grad, expected_grad):
                    torch.testing.assert_close(left, right, atol=1e-9, rtol=1e-8)

    def test_shared_loop_equals_unrolled_layers_and_sums_their_gradients(self):
        task = TaskConfig(symbols=8, max_hops=4)
        config = ModelConfig(width=16, heads=2, layers=1, loops=3, prelude=0, coda=0)
        shared = ToyGPT(config, task)
        unrolled = deepcopy(shared)
        unrolled.config = replace(config, layers=3, loops=1)
        unrolled.core = nn.ModuleList([deepcopy(shared.core[0]) for _ in range(3)])
        inputs, targets = Links(task).batch(4, torch.Generator().manual_seed(2))
        left, right = shared(inputs)[0], unrolled(inputs)[0]
        torch.testing.assert_close(left, right)
        F.cross_entropy(left, targets).backward()
        F.cross_entropy(right, targets).backward()
        for name, parameter in shared.core[0].named_parameters():
            gradients = [dict(block.named_parameters())[name].grad for block in unrolled.core]
            torch.testing.assert_close(parameter.grad, sum(gradients), atol=2e-6, rtol=2e-5)
        self.assertEqual(shared.size(1)["parameters"], shared.size(10)["parameters"])
        self.assertEqual(shared.size(10)["applied_layers"], 10)
        self.assertLess(shared.size()["parameters"], unrolled.size()["parameters"])

    def test_loop_carries_moe_and_recurrent_states_are_repeatable(self):
        task = TaskConfig(symbols=8, max_hops=4)
        inputs, targets = Links(task).batch(4, torch.Generator().manual_seed(1))
        for carry in ("residual", "inject", "gated"):
            with self.subTest(carry=carry):
                config = ModelConfig(width=16, heads=2, mixers="gdn2,full", loops=2,
                                     experts=3, top_k=2, carry=carry)
                model = ToyGPT(config, task)
                logits, auxiliary = model(inputs)
                torch.testing.assert_close(logits, model(inputs)[0])
                (F.cross_entropy(logits, targets) + 0.01 * auxiliary).backward()
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_moe_only_executes_selected_experts_and_top1_router_learns(self):
        moe = MoE(ModelConfig(width=16, heads=2, experts=4, top_k=1))
        with torch.no_grad():
            for i, row in enumerate(moe.router.weight):
                row.fill_((2 - i) * 0.01)
        called = []
        handles = [expert.register_forward_hook(lambda module, inputs, output, i=i: called.append(i))
                   for i, expert in enumerate(moe.experts)]
        x = torch.ones(2, 3, 16)
        output, _ = moe(x, torch.ones(2, 3, dtype=torch.bool))
        output.square().sum().backward()
        self.assertEqual(called, [0])
        self.assertGreater(moe.router.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(moe.experts[1].up.weight.grad)
        for handle in handles:
            handle.remove()

    def test_moe_padding_does_not_affect_outputs_or_balance(self):
        moe = MoE(ModelConfig(width=16, heads=2, experts=4, top_k=2))
        x = torch.randn(2, 3, 16)
        padded = torch.cat((x, torch.randn(2, 2, 16) * 100), dim=1)
        output, balance = moe(x, torch.ones(2, 3, dtype=torch.bool))
        padded_output, padded_balance = moe(padded, torch.tensor([[True, True, True, False, False]]).expand(2, -1))
        torch.testing.assert_close(output, padded_output[:, :3])
        torch.testing.assert_close(balance, padded_balance)

    def test_fact_memory_can_overfit_a_small_random_table(self):
        torch.manual_seed(0)
        config = TaskConfig(task="facts", symbols=8, slots=2, facts=32, heldout=16)
        task = Facts(config)
        model = ToyGPT(ModelConfig(width=32, heads=2, layers=1, prelude=0, coda=0), config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        generator = torch.Generator().manual_seed(10_000)
        inputs, targets = task.examples("seen")
        initial = F.cross_entropy(model(inputs)[0], targets).item()
        for _ in range(120):
            batch, y = task.batch(32, generator)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(batch)[0], y).backward()
            optimizer.step()
        logits = model(inputs)[0]
        self.assertLess(F.cross_entropy(logits, targets).item(), initial * 0.1)
        self.assertGreater((logits.argmax(-1) == targets).float().mean().item(), 0.95)

    def test_accumulation_matches_a_large_batch_update(self):
        from train import train

        task_config = TaskConfig(task="facts", symbols=8, slots=2, facts=32, heldout=16)
        task = Facts(task_config)
        small = ToyGPT(ModelConfig(width=16, heads=2, layers=1, prelude=0, coda=0), task_config)
        large = deepcopy(small)
        options = dict(seed=4, lr=0.003, weight_decay=0.01, steps=3, curriculum=0.6,
                       loop_range=None, aux_weight=0.01, device="cpu", log_every=100)
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            small_dir, large_dir = Path(directory) / "small", Path(directory) / "large"
            small_dir.mkdir()
            large_dir.mkdir()
            accumulated = train(small, task, SimpleNamespace(**options, batch_size=8, accumulation=2), small_dir)
            direct = train(large, task, SimpleNamespace(**options, batch_size=16, accumulation=1), large_dir)
        for left, right in zip(small.parameters(), large.parameters()):
            torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-4)
        self.assertEqual(accumulated["training_examples"], direct["training_examples"])
        self.assertEqual(accumulated["training_tokens"], direct["training_tokens"])


if __name__ == "__main__":
    unittest.main()
