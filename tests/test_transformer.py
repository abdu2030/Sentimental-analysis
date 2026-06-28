import unittest
import numpy as np
from transformer_features import TransformerFeatureExtractor


class TestTransformerFeatureExtractor(unittest.TestCase):

    def test_lazy_loading(self):
        extractor = TransformerFeatureExtractor()
        self.assertFalse(extractor.is_loaded)

    def test_transform_shape(self):
        extractor = TransformerFeatureExtractor()
        texts = ["This is a test.", "Another test text."]
        embeddings = extractor.transform(texts)
        self.assertTrue(extractor.is_loaded)
        self.assertEqual(embeddings.shape, (2, 384))
        self.assertEqual(embeddings.dtype, np.float32)

    def test_empty_list_raises(self):
        extractor = TransformerFeatureExtractor()
        with self.assertRaises(ValueError):
            extractor.transform([])


if __name__ == "__main__":
    unittest.main()
