import unittest

import torch

from ai.spatial_observer import SpatialImagePort, SpatialObserver, board_group, crop_batch, preview_batch, scenes, spatial_query


class SpatialObserverTests(unittest.TestCase):
    def test_read_selection_precision_cost_and_packet_isolation(self):
        data = scenes(1, 9, 'cpu')
        image = data['images'][0]
        source = SpatialImagePort(image, 'board', 3)
        preview = source.preview()
        self.assertEqual(preview.shape, (4, 4))
        location = int(data['location'][0])
        coarse = source.observe(spatial_query(location, 0))
        fine = source.observe(spatial_query(location, 1))
        self.assertEqual(coarse.source_id, 'board')
        self.assertEqual(fine.version, 3)
        self.assertEqual(coarse.returned_scalars, 6)
        self.assertEqual(fine.returned_scalars, 96)
        torch.testing.assert_close(coarse.values, fine.values.mean((1, 2)))
        self.assertEqual(float(coarse.values[5]), 0)
        fine.values.fill_(17); image.zero_(); preview.zero_()
        actual = source.observe(spatial_query(location, 0))
        torch.testing.assert_close(actual.values, coarse.values)
        with self.assertRaises(ValueError):
            source.observe(torch.zeros(5))
        with self.assertRaises(ValueError):
            source.observe(torch.full((6,), float('nan')))

    def test_preview_cannot_reveal_attributes_and_unread_region_isolated(self):
        data = scenes(1, 4, 'cpu')
        image = data['images'][0]
        a = SpatialImagePort(image, 'a')
        changed = image.clone()
        changed[4:] *= -1
        b = SpatialImagePort(changed, 'b')
        torch.testing.assert_close(a.preview(), b.preview(), rtol=0, atol=0)
        query = spatial_query(0, 1)
        changed = image.clone(); changed[:, 4:, 4:] = 42
        c = SpatialImagePort(changed, 'c')
        torch.testing.assert_close(a.observe(query).values, c.observe(query).values, rtol=0, atol=0)

    def test_board_partition_batch_port_equivalence_and_gradients(self):
        train, test = scenes(30, 8, 'cpu', 'train'), scenes(30, 9, 'cpu', 'test')
        self.assertFalse(set(train['board_code'].tolist()) & set(test['board_code'].tolist()))
        self.assertTrue(all(board_group(c) != 0 for c in train['board_code'].tolist()))
        self.assertTrue(all(board_group(c) == 0 for c in test['board_code'].tolist()))
        previews = preview_batch(test['images'])
        crops = crop_batch(test['images'], test['location'])
        for i in range(30):
            source = SpatialImagePort(test['images'][i], str(i))
            torch.testing.assert_close(source.preview(), previews[i], rtol=0, atol=0)
            packet = source.observe(spatial_query(int(test['location'][i]), 1))
            torch.testing.assert_close(packet.values, crops[i], rtol=0, atol=0)
            bit = int(crops[i, 4, 0, 0] > 0) if test['task'][i] == 0 else int(crops[i, 5, 0, 0] < 0)
            self.assertEqual(bit, int(test['labels'][i]))
        model = SpatialObserver(8)
        query, state = model.query(previews, test['target'], test['task'])
        logits = model.answer(crops, True, state)
        loss = torch.nn.functional.cross_entropy(query[:, :4], test['location']) + torch.nn.functional.cross_entropy(logits, test['labels'])
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.controller.parameters()))
        self.assertGreater(model.query_head.weight.grad.abs().sum(), 0)
        self.assertGreater(model.fine_encoder.weight.grad.abs().sum(), 0)


if __name__ == '__main__':
    unittest.main()
