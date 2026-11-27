from pathlib import Path
import tempfile
import unittest

import torch

from ai.generate import load_core
from ai.language import LSTMLanguageModel


class InferenceLoadingTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA memory regression check')
    def test_training_optimizer_payload_does_not_allocate_gpu_memory(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'training.pt'
            core = LSTMLanguageModel(16, 2, 257).eval()
            unused_moment = torch.ones(8_000_000)
            torch.save({'model': core.state_dict(), 'width': 16, 'layers': 2,
                        'vocab_size': 257, 'optimizer': {'unused_moment': unused_moment}}, path)
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            loaded = load_core(path, 'cuda')
            torch.cuda.synchronize()
            peak_extra = torch.cuda.max_memory_allocated() - before
            self.assertLess(peak_extra, unused_moment.numel() * unused_moment.element_size() // 2)
            self.assertTrue(all(p.is_cuda for p in loaded.parameters()))
            for name, value in core.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[name].cpu()), name)


if __name__ == '__main__':
    unittest.main()
