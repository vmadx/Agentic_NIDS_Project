import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.create_litnet_sample import create_stratified_sample


class CreateLitnetSampleTests(unittest.TestCase):
    def test_stratified_counts_are_exact_and_reproducible(self):
        labels = ["class_a"] * 17 + ["class_b"] * 9 + ["class_c"] * 4
        frame = pd.DataFrame(
            {
                "row_id": range(len(labels)),
                "attack_t": labels,
            }
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            source = directory / "source.csv"
            first_output = directory / "first.csv"
            second_output = directory / "second.csv"
            frame.to_csv(source, index=False)

            source_counts, sampled_counts = create_stratified_sample(
                source, first_output, 0.3, "attack_t", 42, 4
            )
            create_stratified_sample(
                source, second_output, 0.3, "attack_t", 42, 4
            )

            sample = pd.read_csv(first_output)
            self.assertEqual(sum(sampled_counts.values()), 9)
            self.assertEqual(
                dict(sample["attack_t"].value_counts()),
                {"class_a": 5, "class_b": 3, "class_c": 1},
            )
            self.assertEqual(len(sample["row_id"].unique()), len(sample))
            self.assertEqual(source_counts["class_a"], 17)
            pd.testing.assert_frame_equal(sample, pd.read_csv(second_output))


if __name__ == "__main__":
    unittest.main()
