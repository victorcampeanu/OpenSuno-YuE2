"""AMD GPUs on Linux: detection without torch, and the ROCm attention fallback.

The attention tests need the generator runtime: run them with .cuda-venv/bin/python. They do not
need an AMD GPU, because they load cuda_engine with torch.version.hip set either way.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parents[1]/'app'))
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hardware

ROOT = Path(__file__).resolve().parents[1]
# rocminfo's layout; an AMD CPU is listed first and also says "AMD".
ROCMINFO = '''*******
Agent 1
*******
  Name:                    AMD Ryzen 9 7950X 16-Core Processor
  Marketing Name:          AMD Ryzen 9 7950X 16-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1100
  Marketing Name:          AMD Radeon RX 7900 XTX
  Device Type:             GPU
*** Done ***
'''


class AmdDetectionTest(unittest.TestCase):
    def setUp(self):
        hardware.detect_amd_gpu.cache_clear()
        self.addCleanup(hardware.detect_amd_gpu.cache_clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.drm = Path(tmp.name)

    def card(self, name, vendor, vram=None):
        device = self.drm / name / 'device'
        device.mkdir(parents=True)
        (device / 'vendor').write_text(vendor + '\n')
        if vram is not None:
            (device / 'mem_info_vram_total').write_text(f'{vram}\n')

    def detect(self, rocminfo=ROCMINFO):
        run = lambda *args, **kwargs: SimpleNamespace(stdout=rocminfo)
        with patch.object(hardware, 'Path', lambda path: self.drm), patch.object(hardware.sys, 'platform', 'linux'), \
             patch.object(hardware.shutil, 'which', return_value=None), patch.object(hardware.subprocess, 'run', run):
            return hardware.detect_amd_gpu()

    def test_amd_card_reports_as_cuda_with_its_largest_vram(self):
        self.card('card0', '0x1002', 512 * 2**20)    # integrated graphics
        self.card('card1', '0x1002', 24 * 2**30)
        self.card('card2', '0x8086', 8 * 2**30)      # not AMD
        self.assertEqual(self.detect(), {'kind': 'cuda', 'vendor': 'amd', 'name': 'AMD Radeon RX 7900 XTX',
                                         'memory_gb': 24.0, 'count': 2})

    def test_cards_without_vram_info_and_other_vendors_are_ignored(self):
        self.card('card0', '0x10de', 16 * 2**30)     # NVIDIA
        self.card('card1', '0x1002')                 # AMD without a VRAM report
        self.assertIsNone(self.detect())

    def test_name_falls_back_when_rocminfo_is_unavailable(self):
        self.card('card0', '0x1002', 16 * 2**30)
        def missing(*args, **kwargs):
            raise FileNotFoundError('rocminfo')
        with patch.object(hardware, 'Path', lambda path: self.drm), patch.object(hardware.sys, 'platform', 'linux'), \
             patch.object(hardware.shutil, 'which', return_value=None), patch.object(hardware.subprocess, 'run', missing):
            self.assertEqual(hardware.detect_amd_gpu()['name'], 'AMD Radeon GPU')

    def test_only_linux_looks_for_amd_cards(self):
        self.card('card0', '0x1002', 16 * 2**30)
        with patch.object(hardware, 'Path', lambda path: self.drm), patch.object(hardware.sys, 'platform', 'win32'):
            self.assertIsNone(hardware.detect_amd_gpu())

    def test_detect_gpu_offers_the_cuda_runtime_on_amd(self):
        amd = {'kind': 'cuda', 'vendor': 'amd', 'name': 'AMD Radeon RX 7900 XTX', 'memory_gb': 24.0, 'count': 1}
        with patch.object(hardware.sys, 'platform', 'linux'), patch.object(hardware.shutil, 'which', return_value=None), \
             patch.object(hardware, 'detect_amd_gpu', return_value=amd):
            self.assertEqual(hardware.detect_gpu(), amd)
        with patch.object(hardware.sys, 'platform', 'linux'), patch.object(hardware.shutil, 'which', return_value=None), \
             patch.object(hardware, 'detect_amd_gpu', return_value=None):
            self.assertEqual(hardware.detect_gpu()['kind'], 'none')


@unittest.skipUnless(sys.platform != 'win32' and importlib.util.find_spec('yue2'),
                     'Requires the CUDA/ROCm generator environment (.cuda-venv) outside Windows')
class RocmAttentionTest(unittest.TestCase):
    def load_engine(self, hip):
        """Import a fresh cuda_engine as a ROCm (hip set) or NVIDIA build; return the GraphAR it leaves installed."""
        import torch
        from yue2 import cuda_graph
        original = cuda_graph.GraphAR
        self.addCleanup(setattr, cuda_graph, 'GraphAR', original)
        spec = importlib.util.spec_from_file_location(f'cuda_engine_{hip}', ROOT / 'app/cuda_engine.py')
        with patch.object(torch.version, 'hip', hip):
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
        return cuda_graph.GraphAR, original

    def backend_for(self, graph, original, **kwargs):
        seen = {}
        def record(self, *args, **kwargs):
            seen.update(kwargs)
        with patch.object(original, '__init__', record):
            graph('model', ['prefix'], 8, **kwargs)
        return seen.get('attention_backend', 'auto')

    def test_rocm_defaults_to_sdpa_attention(self):
        graph, original = self.load_engine('7.1.0')
        self.assertIsNot(graph, original)
        self.assertEqual(self.backend_for(graph, original), 'sdpa')
        self.assertEqual(self.backend_for(graph, original, attention_backend='auto'), 'sdpa')

    def test_rocm_keeps_an_explicit_backend(self):
        graph, original = self.load_engine('7.1.0')
        self.assertEqual(self.backend_for(graph, original, attention_backend='flash'), 'flash')

    def test_nvidia_builds_keep_upstream_dispatch(self):
        graph, original = self.load_engine(None)
        self.assertIs(graph, original)


if __name__ == '__main__':
    unittest.main()
