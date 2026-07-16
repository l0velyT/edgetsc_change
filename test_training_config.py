import unittest
from types import SimpleNamespace

from main import (
    apply_training_defaults,
    build_loss_function,
    normalize_fold_argument,
    summarize_cv_results,
)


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

    def test_paderborn_fold_argument_requires_validation(self):
        self.assertEqual(normalize_fold_argument('Paderborn', 1, '0'), 0)
        self.assertEqual(normalize_fold_argument('Paderborn', 1, 'all'), 'all')
        with self.assertRaisesRegex(ValueError, 'requires --if-valid 1'):
            normalize_fold_argument('Paderborn', 0, '0')
        with self.assertRaisesRegex(ValueError, 'requires --fold'):
            normalize_fold_argument('Paderborn', 1, None)
        with self.assertRaisesRegex(ValueError, '0..4'):
            normalize_fold_argument('Paderborn', 1, '5')
        with self.assertRaisesRegex(ValueError, 'only valid'):
            normalize_fold_argument('BasicMotions', 1, '0')

    def test_baseline_cross_entropy_has_no_class_weights(self):
        self.assertIsNone(build_loss_function().weight)

    def test_cv_summary_reports_population_statistics_and_summed_confusion(self):
        fold_results = []
        for fold in range(5):
            fold_results.append({
                'fold': fold,
                'test_metrics': {'acc': fold / 10, 'bacc': (fold + 1) / 10},
                'per_class_recall': [fold / 10, fold / 10 + 0.1, fold / 10 + 0.2],
                'confusion_matrix': [[fold, 0, 0], [0, fold + 1, 0], [0, 0, fold + 2]],
            })

        summary = summarize_cv_results(fold_results)

        self.assertAlmostEqual(summary['test_metrics']['acc']['mean'], 0.2)
        self.assertAlmostEqual(summary['test_metrics']['acc']['std'], 2 ** 0.5 / 10)
        self.assertEqual(summary['per_class_recall']['mean'], [0.2, 0.3, 0.4])
        self.assertEqual(summary['confusion_matrix_sum'], [[10, 0, 0], [0, 15, 0], [0, 0, 20]])


if __name__ == '__main__':
    unittest.main()
