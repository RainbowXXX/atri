from pathlib import Path
import tempfile
import unittest

import torch

from ai.query_adaptation import QueryAdaptiveSession
from ai.spatial_facts import SpatialFactSession
from ai.spatial_language import questions
from ai.spatial_observer import RemappedSpatialPort, SpatialImagePort, scenes, spatial_query, preview_batch
import test_spatial_facts


class QueryAdaptationTests(unittest.TestCase):
    def test_mapped_endpoint_preserves_request_and_actual_packet(self):
        data = scenes(1, 9, 'cpu')
        remapped = RemappedSpatialPort(data['images'][0], 'mapped')
        for slot in range(4):
            for precision in range(2):
                request = spatial_query(slot, precision)
                packet = remapped.observe(request)
                canonical = SpatialImagePort(data['images'][0], 'base').observe(
                    spatial_query(remapped.region_map[slot], remapped.precision_map[precision]))
                torch.testing.assert_close(packet.values, canonical.values, rtol=0, atol=0)
                torch.testing.assert_close(packet.query, request, rtol=0, atol=0)
                self.assertEqual(packet.region, canonical.region)
                self.assertEqual(packet.fine, canonical.fine)
        with self.assertRaises(ValueError):
            RemappedSpatialPort(data['images'][0], 'bad', region_map=(0, 0, 1, 2))

    def test_policy_and_content_optimizers_isolated_versions_and_resume(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                bridge = test_spatial_facts.SpatialFactTests().bridge(device)
                session = QueryAdaptiveSession(bridge, rank=4, steps=2, replay_capacity=2, query_capacity=4)
                data = scenes(4, 5, device)
                preview, prompts = preview_batch(data['images']), questions(data)
                query, state = session.control(preview, prompts)
                content = {k: v.clone() for k, v in session.adapter.state_dict().items()}
                update = session.observe_query_feedback(preview, prompts, [1, 1, 1, 1], [0, 0, 0, 0], 1, steps=10)
                self.assertLess(update['loss_after'], update['loss_before'])
                self.assertTrue(all(torch.equal(v, session.adapter.state_dict()[k]) for k, v in content.items()))
                changed, other_state = session.control(preview, prompts)
                self.assertFalse(torch.equal(query, changed))
                for a, b in zip(state, other_state):
                    for x, y in zip(a, b):
                        torch.testing.assert_close(x, y, rtol=0, atol=0)
                policy = {k: v.clone() for k, v in session.query_adapter.state_dict().items()}
                session.observe_feedback('where a?', 'b', 1)
                prediction = session.observe(RemappedSpatialPort(data['images'][0], 'mapped'), prompts[0], 3)
                session.observe_packet_feedback(prediction, 'c')
                self.assertTrue(all(torch.equal(v, session.query_adapter.state_dict()[k]) for k, v in policy.items()))
                torch.testing.assert_close(session.control(preview, prompts)[0], changed, rtol=0, atol=0)
                session.observe_query_feedback(preview[:1], prompts[:1], [2], [1], 2, steps=2)
                self.assertEqual(len(session.query_feedback), 1)
                self.assertTrue(all(v['version'] == 2 for v in session.query_feedback.values()))
                with self.assertRaises(ValueError):
                    session.observe_query_feedback(preview, prompts, [1]*4, [0]*4, 1, steps=2)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'query.pt'
                    session.save(path, 'core')
                    with self.assertRaises(ValueError):
                        SpatialFactSession.load(bridge, path, 'core')
                    restored = QueryAdaptiveSession.load(bridge, path, 'core')
                    session.observe_query_feedback(preview[:1], prompts[:1], [3], [0], 3, steps=2)
                    restored.observe_query_feedback(preview[:1], prompts[:1], [3], [0], 3, steps=2)
                    for k, v in session.query_adapter.state_dict().items():
                        torch.testing.assert_close(v, restored.query_adapter.state_dict()[k], rtol=0, atol=0)
                self.assertTrue(all(p.grad is None for p in bridge.parameters()))


if __name__ == '__main__':
    unittest.main()
