import unittest

import torch

from rating_lstm.models import RatingRegressor


class RatingModelTests(unittest.TestCase):
    def make_model(self, variant):
        torch.manual_seed(7)
        return RatingRegressor(
            variant=variant,
            num_users=3,
            num_items=4,
            target_mean=4.0,
            item_embedding_dim=8,
            rating_embedding_dim=4,
            hidden_dim=8,
            lstm_layers=2,
            lstm_dropout=0.1,
            head_hidden_dim=12,
            head_dropout=0.1,
        )

    def test_both_models_predict_bounded_ratings_and_share_head_shapes(self):
        batch = {
            "users": torch.tensor([0, 1]),
            "target_items": torch.tensor([1, 2]),
            "history_items": torch.tensor([[0, 3], [4, 4]]),
            "history_ratings": torch.tensor([[4, 2], [5, 5]]),
            "lengths": torch.tensor([2, 0]),
        }
        pooled = self.make_model("pooled")
        lstm = self.make_model("lstm")
        for model in (pooled, lstm):
            model.eval()
            prediction = model(**batch)
            self.assertEqual(prediction.shape, (2,))
            self.assertTrue(torch.isfinite(prediction).all())
            self.assertTrue(torch.all((prediction >= 1) & (prediction <= 5)))
        self.assertEqual(pooled.head[0].weight.shape, lstm.head[0].weight.shape)
        self.assertEqual(
            pooled.item_embedding.weight.shape,
            lstm.item_embedding.weight.shape,
        )
        self.assertEqual(
            pooled.rating_embedding.weight.shape,
            lstm.rating_embedding.weight.shape,
        )

    def test_pooled_prediction_does_not_depend_on_history_order(self):
        model = self.make_model("pooled")
        model.eval()
        common = {
            "users": torch.tensor([0]),
            "target_items": torch.tensor([2]),
            "lengths": torch.tensor([3]),
        }
        first = model(
            **common,
            history_items=torch.tensor([[0, 1, 3]]),
            history_ratings=torch.tensor([[4, 2, 3]]),
        )
        reordered = model(
            **common,
            history_items=torch.tensor([[3, 0, 1]]),
            history_ratings=torch.tensor([[3, 4, 2]]),
        )
        torch.testing.assert_close(first, reordered, rtol=0, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
