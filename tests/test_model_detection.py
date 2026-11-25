import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from model_detection import _load_label_classes, _restore_feature_encoder_runtime_defaults


class RestoreFeatureEncoderRuntimeDefaultsTests(unittest.TestCase):
    def test_adds_defaults_missing_from_legacy_encoder(self):
        encoder = SimpleNamespace()

        restored = _restore_feature_encoder_runtime_defaults(encoder)

        self.assertIs(restored, encoder)
        self.assertEqual(encoder.min_group_lumping_, {})
        self.assertFalse(encoder.keep_components)

    def test_preserves_existing_encoder_state(self):
        encoder = SimpleNamespace(
            min_group_lumping_={"feature": {"rare": "other"}},
            keep_components=True,
        )

        _restore_feature_encoder_runtime_defaults(encoder)

        self.assertEqual(encoder.min_group_lumping_, {"feature": {"rare": "other"}})
        self.assertTrue(encoder.keep_components)

    def test_loads_classes_from_mapping_in_encoded_order(self):
        with tempfile.TemporaryDirectory() as directory:
            mapping_path = Path(directory) / "label_mapping.csv"
            mapping_path.write_text(
                "class_name,class_id\nattack,1\nbenign,0\n",
                encoding="utf-8",
            )

            labels = _load_label_classes(Path(directory), joblib_module=None)

        self.assertEqual(labels, ["benign", "attack"])


if __name__ == "__main__":
    unittest.main()
