import unittest
from unittest.mock import patch

import numpy as np

import scipy.linalg

from BDA import BDA, estimate_mu


class TestBDA(unittest.TestCase):
    X = np.array([[1., 0.], [0., 1.], [0.9, 0.1], [0.1, 0.9]])
    y = np.array([1, 2, 1, 2])

    def test_equal_domains_have_no_distance(self):
        self.assertEqual(estimate_mu(self.X, self.y, self.X, self.y), 0)

    def test_no_shared_labels(self):
        self.assertEqual(estimate_mu(self.X, self.y, self.X, self.y + 2), 0)

    def test_marginal_term_stays_fixed(self):
        target = self.X + [0.15, 0.025]
        with patch("BDA.scipy.linalg.eig", wraps=scipy.linalg.eig) as eig:
            BDA(dim=2, T=3, mu=0.).fit_predict(self.X, self.y, target, self.y)
        np.testing.assert_allclose(
            eig.call_args_list[2].args[0], eig.call_args_list[0].args[0])

    def test_relabelled_classes(self):
        for labels in (self.y - 1, self.y * 3):
            with self.subTest(labels=labels):
                model = BDA(dim=2, T=3, estimate_mu=True)
                _, predictions, _ = model.fit_predict(
                    self.X, labels[:, None], self.X, labels)
                np.testing.assert_array_equal(predictions, labels)

    def test_class_absent_from_target_predictions(self):
        target = self.X[[0, 2]]
        for mode in ("BDA", "WBDA"):
            with self.subTest(mode=mode):
                model = BDA(dim=2, T=3, mode=mode, estimate_mu=True)
                _, predictions, scores = model.fit_predict(
                    self.X, self.y, target, self.y[[0, 2]])
                np.testing.assert_array_equal(predictions, [1, 1])
                self.assertEqual(scores, [1., 1., 1.])


if __name__ == "__main__":
    unittest.main()
