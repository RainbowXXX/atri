import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from ai.subword import train
from ai.language import LSTMLanguageModel


class SubwordPrecisionTests(unittest.TestCase):
    def fixture(self, root):
        from tokenizers import Tokenizer, models
        data = root / 'data'; data.mkdir()
        tokenizer = Tokenizer(models.WordLevel({'[EOS]': 0, '[UNK]': 1, 'a': 2, 'b': 3}, unk_token='[UNK]'))
        tokenizer.save(str(data / 'tokenizer.json'))
        (data / 'metadata.json').write_text(json.dumps({'vocab_size': 4, 'eos': 0}))
        torch.save([torch.tensor([2, 3] * 20 + [0])], data / 'train.pt')
        torch.save([torch.tensor([3, 3, 2] * 14 + [0])], data / 'validation.pt')
        return data

    def args(self, data, output, steps, resume=None, device='cuda', precision='bf16'):
        return argparse.Namespace(data=data, output=output, steps=steps, resume=resume,
            device=device, precision=precision, seed=82, width=16, layers=2, lr=0.001,
            batch_size=2, seq_length=8, eval_batches=1, online_episodes=1,
            log_every=1, save_every=1)

    def test_bf16_requires_cuda(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'BF16 training requires'):
                train(self.args(data, root / 'output', 2, device='cpu'))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), 'CUDA BF16 required')
    def test_actual_cuda_autocast_resume_and_precision_change_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = self.fixture(root)
            dtypes = []
            evaluation_dtypes = []

            def hook(module, inputs, output):
                if isinstance(module, torch.nn.LSTM) and torch.is_grad_enabled():
                    dtypes.append(output[0].dtype)
                elif isinstance(module, torch.nn.LSTM):
                    evaluation_dtypes.append(output[0].dtype)

            handle = torch.nn.modules.module.register_module_forward_hook(hook)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    train(self.args(data, root / 'full', 4))
                    train(self.args(data, root / 'part', 2))
                    train(self.args(data, root / 'resumed', 4, root / 'part/latest.pt'))
            finally:
                handle.remove()
            self.assertTrue(dtypes)
            self.assertEqual(set(dtypes), {torch.bfloat16})
            self.assertEqual(set(evaluation_dtypes), {torch.float32})
            full = torch.load(root / 'full/checkpoint.pt', weights_only=True)
            resumed = torch.load(root / 'resumed/checkpoint.pt', weights_only=True)
            self.assertEqual(full['data_sha256']['training_precision'], 'bf16')
            for key, value in full['model'].items():
                self.assertEqual(value.dtype, torch.float32)
                self.assertTrue(torch.equal(value, resumed['model'][key]), key)
            for state in resumed['optimizer']['state'].values():
                for key in ('exp_avg', 'exp_avg_sq'):
                    self.assertEqual(state[key].dtype, torch.float32)
                    self.assertTrue(torch.isfinite(state[key]).all())
            with self.assertRaisesRegex(ValueError, 'matching data hashes'):
                train(self.args(data, root / 'wrong', 4, root / 'part/latest.pt', precision='fp32'))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), 'CUDA BF16 required')
    def test_bf16_state_continuation_backpropagates_through_frozen_core(self):
        torch.manual_seed(82)
        model = LSTMLanguageModel(16, 2, 16).cuda().eval().requires_grad_(False)
        offset = torch.randn(1, 16, device='cuda', requires_grad=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            _, state = model.hidden_advance(torch.tensor([[1, 2]], device='cuda'), embedding_offset=offset)
            output, _ = model.hidden_advance(torch.tensor([[3, 4]], device='cuda'), state)
            loss = output.float().square().mean()
        self.assertTrue(all(h.dtype == c.dtype == torch.bfloat16 for h, c in state))
        loss.backward()
        self.assertTrue(torch.isfinite(offset.grad).all())
        self.assertGreater(offset.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
