import unittest
from types import SimpleNamespace

from main import apply_training_defaults


class TrainingDefaultsTest(unittest.TestCase):
    @staticmethod
    def args(dataset, **overrides):
        values = {
            'dataset': dataset,
            'batch_size': None,
            'epochs': None,
            'learning_rate': None,
            'val_interval': None,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_paderborn_uses_held_out_folder_defaults(self):
        args = apply_training_defaults(self.args('Paderborn'))

        self.assertEqual(args.batch_size, 32)
        self.assertEqual(args.epochs, 20)
        self.assertEqual(args.learning_rate, 1e-3)
        self.assertEqual(args.val_interval, 5)

    def test_other_datasets_keep_original_defaults(self):
        args = apply_training_defaults(self.args('ArticularyWordRecognition'))

        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.epochs, 200)
        self.assertEqual(args.learning_rate, 1e-2)
        self.assertEqual(args.val_interval, 1)

    def test_explicit_command_line_values_are_preserved(self):
        args = apply_training_defaults(self.args(
            'Paderborn', batch_size=24, epochs=10, learning_rate=3e-4, val_interval=2
        ))

        self.assertEqual(args.batch_size, 24)
        self.assertEqual(args.epochs, 10)
        self.assertEqual(args.learning_rate, 3e-4)
        self.assertEqual(args.val_interval, 2)


if __name__ == '__main__':
    unittest.main()
