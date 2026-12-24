"""Public input validation and parity with completed research prediction runs."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from vegbench.analysis import compute_metrics as scoring
from vegbench.benchmark import load_benchmark, select_regime
from vegbench.cli import main
from vegbench.core.multilabel_utils import training_label_indices, evaluation_match
from vegbench.core.prediction_utils import (
    load_splits, save_classes, save_json, save_predictions, save_training_ids,
    select_training_budget,
)
from vegbench.embeddings import load_embeddings


class PublicCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.benchmark = self.root / 'benchmark.csv'
        rows = []
        for split, count in [('train', 8), ('val', 4), ('test_strat', 3), ('test_aa', 3)]:
            for index in range(count):
                label = 'A' if index % 2 == 0 else 'B'
                row = {'SurveyID': f'{split}_{index:03}', 'split': split, 'Alliance': label,
                       'CWHR': 'A; B' if label == 'A' else 'C',
                       'SurveyDate': '2019-01-01' if index != 0 else '2010-01-01'}
                for level, column in scoring.HIERARCHY_COLUMNS.items():
                    row.setdefault(column, f'{level}_{label}')
                rows.append(row)
        rows[-1]['Alliance'] = 'UNSEEN'
        self.frame = pd.DataFrame(rows)
        self.frame.to_csv(self.benchmark, index=False)
        self.predictions = self.root / 'predictions.csv'
        test = self.frame.loc[self.frame['split'].str.startswith('test')]
        self.test_predictions = pd.DataFrame({'survey_point_id': test.SurveyID, 'predicted_label': 'A'})
        self.test_predictions.to_csv(self.predictions, index=False)
        self.output = self.root / 'metrics'

    def call(self, *flags):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(list(map(str, flags)))

    def evaluate(self, *flags):
        return self.call('evaluate', '--benchmark', self.benchmark,
                         '--predictions', self.predictions, '--output-dir', self.output, *flags)

    def test_minimal_test_predictions_derive_truth_splits_and_eligibility(self):
        # These conflicting user columns must never determine the result.
        supplied = self.test_predictions.assign(true_label='wrong', split='train', true_class_in_train=False)
        supplied.to_csv(self.predictions, index=False)
        self.assertEqual(self.evaluate(), 0)
        result = json.loads((self.output / 'metrics.json').read_text())
        self.assertEqual(set(result['metrics']), {'test', 'test_strat', 'test_aa'})
        combined = result['metrics']['test']
        self.assertEqual(combined['total_rows'], 6)
        self.assertEqual(combined['evaluated_rows'], 5)
        self.assertEqual(combined['excluded_unseen_class_rows'], 1)
        self.assertAlmostEqual(combined['accuracy'], 3 / 5)
        self.assertNotIn('top_5_accuracy', combined)
        self.assertTrue(result['hierarchy_available'])
        self.assertIn('hierarchical_f1', combined)
        self.assertTrue((self.output / 'test_aa_confusion_matrix.csv').exists())
        self.assertEqual(len(pd.read_csv(self.output / 'run_metrics.csv')), 3)

    def test_rankings_score_all_metrics_when_training_vocabulary_exhausted(self):
        self.test_predictions.assign(predicted_label_2='B').to_csv(self.predictions, index=False)
        self.evaluate()
        metrics = json.loads((self.output / 'metrics.json').read_text())['metrics']['test']
        self.assertEqual(metrics['top_30_accuracy'], 1)

    def test_invalid_predictions_fail_without_outputs(self):
        examples = [
            self.test_predictions.iloc[:-1],
            pd.concat([self.test_predictions, self.test_predictions.iloc[:1]]),
            self.test_predictions.assign(predicted_label='unknown'),
            self.test_predictions.assign(predicted_label=''),
            self.test_predictions.assign(predicted_label_2='A'),
            self.test_predictions.assign(predicted_label_3='B'),
            self.test_predictions.assign(survey_point_id='unknown'),
        ]
        for supplied in examples:
            with self.subTest(columns=list(supplied)):
                supplied.to_csv(self.predictions, index=False)
                with self.assertRaises(SystemExit) as error:
                    self.evaluate()
                self.assertEqual(error.exception.code, 2)
                self.assertFalse(self.output.exists())

    def test_check_does_not_write(self):
        self.evaluate('--mode', 'check')
        self.assertFalse(self.output.exists())

    def test_custom_training_ids_control_class_eligibility(self):
        ids = self.root / 'train_ids.csv'
        pd.DataFrame({'survey_point_id': ['train_000']}).to_csv(ids, index=False)
        self.evaluate('--train-ids', ids)
        result = json.loads((self.output / 'metrics.json').read_text())
        self.assertEqual(result['metrics']['test']['evaluated_rows'], 3)
        self.assertEqual(result['metrics']['test']['accuracy'], 1)
        self.assertEqual(result['provenance']['training_protocol'], 'custom')
        pd.DataFrame({'survey_point_id': ['test_aa_000']}).to_csv(ids, index=False)
        with self.assertRaises(SystemExit):
            self.evaluate('--train-ids', ids)

    def test_reduced_budget_reconstructs_sampler_membership(self):
        with self.assertRaises(SystemExit):
            self.evaluate('--budget', .5)
        self.evaluate('--budget', .5, '--seed', 2)
        result = json.loads((self.output / 'metrics.json').read_text())
        splits = load_splits(self.benchmark, 'alliance')
        expected = select_training_budget(splits.train, .5, 2)
        self.assertEqual(result['provenance']['train_ids'], expected.survey_point_id.tolist())

    def make_research_run(self, target):
        splits = load_splits(self.benchmark, target)
        run = self.root / f'research_{target}'
        run.mkdir()
        save_json({'target': target, 'source': 'global', 'budget': 1., 'seed': 0,
                   'data_variant': 'fixed', 'benchmark': str(self.benchmark),
                   'evaluation_match': evaluation_match(target)}, run / 'config.json')
        save_json({}, run / 'selection.json')
        save_classes(splits.class_names, run / 'classes.csv')
        save_training_ids(splits.train, run / 'train_ids.csv')
        seen = training_label_indices(splits.train)
        for name in ('train', 'val', 'test'):
            rows = getattr(splits, name)
            probabilities = np.tile(np.linspace(1, .1, len(seen)), (len(rows), 1))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            save_predictions(rows, probabilities, splits.class_names, run / f'{name}_predictions.csv',
                             training_labels=seen, probability_classes=np.asarray(seen))
        return run

    def test_external_predictions_match_research_scoring_including_atomic_labels(self):
        for target in ('alliance', 'cwhr'):
            with self.subTest(target=target):
                run = self.make_research_run(target)
                expected = scoring.evaluate_run(run, self.root / f'expected_{target}')
                self.predictions = run / 'test_predictions.csv'
                self.evaluate('--target', target)
                actual = json.loads((self.output / 'metrics.json').read_text())['metrics']
                for row in expected:
                    if row['split'] in actual:
                        for metric, value in actual[row['split']].items():
                            self.assertEqual(value, row[metric], (target, row['split'], metric))

    def test_existing_run_interface_and_check(self):
        run = self.make_research_run('alliance')
        self.call('evaluate', '--results-root', run, '--output-dir', self.output, '--mode', 'check')
        self.assertFalse(self.output.exists())
        self.call('evaluate', '--results-root', run, '--output-dir', self.output)
        self.assertTrue((self.output / 'run_metrics.csv').exists())

    def write_embeddings(self):
        path = self.root / 'embeddings.npz'
        values = np.array([[2., 0.] if label == 'A' else [0., 2.] for label in self.frame.Alliance])
        np.savez(path, survey_point_id=self.frame.SurveyID.to_numpy(dtype=str), embeddings=values)
        return path

    def test_npz_and_parquet_normalize_identically_and_preserve_id_order(self):
        source = self.write_embeddings()
        first = load_embeddings(source)
        parquet = self.root / 'embeddings.parquet'
        first.frame.assign(irrelevant_metadata=123).to_parquet(parquet, index=False)
        second = load_embeddings(parquet)
        pd.testing.assert_frame_equal(first.frame, second.frame)
        self.assertEqual(first.columns, second.columns)

    def test_alphaearth_style_columns_work_without_rewriting_or_scaling(self):
        path = self.root / 'alphaearth.parquet'
        values = np.arange(len(self.frame) * 64, dtype=np.float32).reshape(len(self.frame), 64) / 1000
        columns = [f'A{index:02}' for index in range(64)]
        frame = pd.DataFrame(values, columns=columns).assign(
            survey_point_id=self.frame.SurveyID, alphaearth_status='ok', embedding_year=2018,
            longitude=-120., latitude=38., alliance_label=self.frame.Alliance)
        # File column order and similarly named metadata must not affect selection.
        frame = frame[list(reversed(frame.columns))].assign(A_metadata=123, A64_note='metadata')
        frame.to_parquet(path, index=False)
        original = path.read_bytes()
        loaded = load_embeddings(path, prefix='A')
        self.assertEqual(loaded.columns, columns)
        np.testing.assert_array_equal(loaded.frame[columns].to_numpy(), values)
        self.assertEqual(path.read_bytes(), original)
        output = self.root / 'prefix_check'
        self.call('embeddings', '--benchmark', self.benchmark, '--embeddings', path,
                  '--feature-prefix', 'A', '--output-root', output, '--mode', 'check')
        self.assertFalse(output.exists())

    def test_feature_selection_rejects_incompatible_or_missing_columns(self):
        source = self.write_embeddings()
        with self.assertRaises(ValueError):
            load_embeddings(source, prefix='A')
        path = self.root / 'features.parquet'
        pd.DataFrame({'survey_point_id': ['x'], 'A00': [1.]}).to_parquet(path, index=False)
        for prefix in ('unknown', ''):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                load_embeddings(path, prefix=prefix)
        with self.assertRaises(ValueError):
            load_embeddings(path, ['A00'], prefix='A')
        with self.assertRaises(SystemExit):
            self.call('embeddings', '--benchmark', self.benchmark, '--embeddings', path,
                      '--feature-prefix', 'A', '--feature-columns', 'A00', '--mode', 'check')

    def test_invalid_embedding_arrays_are_rejected(self):
        path = self.root / 'bad.npz'
        for values in (np.ones((2, 1)), np.empty((len(self.frame), 0)),
                       np.full((len(self.frame), 1), np.nan)):
            with self.subTest(shape=values.shape):
                np.savez(path, survey_point_id=self.frame.SurveyID.to_numpy(dtype=str), embeddings=values)
                with self.assertRaises(ValueError):
                    load_embeddings(path)
        np.savez(path, survey_point_id=np.array(['A', 'B'], dtype=object), embeddings=np.ones((2, 1)))
        with self.assertRaises(ValueError):
            load_embeddings(path)

    def test_embedding_plan_check_and_missing_coverage(self):
        source = self.write_embeddings()
        output = self.root / 'embedding_results'
        command = ['embeddings', '--benchmark', self.benchmark, '--embeddings', source,
                   '--output-root', output, '--seeds', 0]
        self.call(*command, '--mode', 'plan')
        self.call(*command, '--mode', 'check')
        self.assertFalse(output.exists())
        np.savez(source, survey_point_id=np.array(['train_000']), embeddings=np.ones((1, 2)))
        with self.assertRaises(SystemExit):
            self.call(*command, '--mode', 'check')
        self.assertFalse(output.exists())

    def test_embedding_training_matches_registered_numeric_probe(self):
        from vegbench.core.probe_embeddings.probing_utils import EmbeddingConfig, FeatureSpec
        from vegbench.core.probe_embeddings.train import train
        source = self.write_embeddings()
        loaded = load_embeddings(source)
        parquet = self.root / 'registered.parquet'
        loaded.frame.to_parquet(parquet, index=False)
        adapter = EmbeddingConfig('registered', 'Registered', self.root / 'embedding.json',
                                  self.root, {'global': str(parquet)}, 'global',
                                  FeatureSpec(prefix='feature_', count=2, digits=1), {})
        output = self.root / 'embedding_results'
        self.call('embeddings', '--benchmark', self.benchmark, '--embeddings', source,
                  '--output-root', output, '--model-name', 'user', '--source', 'global',
                  '--targets', 'alliance', '--seeds', 0, '--fix-hyperparameters', '--csv-only')
        public = next((output / 'predictions').rglob('selection.json')).parent
        from argparse import Namespace
        options = Namespace(benchmark=self.benchmark, embedding_model='registered', source='global',
                            probe='linear', target='alliance', budget=1., seed=0, workers=1,
                            data_variant='fixed', fix_hyperparameters=True, csv_only=True,
                            output_root=self.root / 'research')
        with redirect_stdout(io.StringIO()):
            reference = train(options, embedding=adapter)
        for name in ('train_ids.csv', 'classes.csv', 'train_predictions.csv',
                     'val_predictions.csv', 'test_predictions.csv', 'selection.json'):
            self.assertEqual((public / name).read_text(), (reference / name).read_text(), name)
        self.assertTrue((output / 'metrics/run_metrics.csv').exists())
        self.assertFalse((public / 'model.joblib').exists())
        with self.assertRaises(SystemExit):
            self.call('embeddings', '--benchmark', self.benchmark, '--embeddings', source,
                      '--output-root', output, '--model-name', 'user', '--source', 'global', '--seeds', 0)

    def test_release_aliases_and_temporal_cohort_preserve_membership(self):
        aliases = self.frame.rename(columns={'SurveyID': 'survey_point_id', 'Alliance': 'survey_alliance'})
        aliases.to_csv(self.benchmark, index=False)
        loaded = load_benchmark(self.benchmark)
        self.assertEqual(loaded.SurveyID.tolist(), self.frame.SurveyID.tolist())
        fixed = select_regime(loaded, 'fixed_s2')
        aligned = select_regime(loaded, 'coregistered_s2')
        pd.testing.assert_frame_equal(fixed, aligned)
        self.assertTrue((fixed.SurveyDate == '2019-01-01').all())

    def test_mixed_embedding_date_variants_are_rejected(self):
        with self.assertRaises(SystemExit):
            self.call('embeddings', '--benchmark', self.benchmark, '--embeddings', self.write_embeddings(),
                      '--regimes', 'fixed_all_years', 'coregistered_s2')

    def test_default_seed_grid_search_and_atomic_probe_training(self):
        output = self.root / 'atomic_probes'
        self.call('embeddings', '--benchmark', self.benchmark, '--embeddings', self.write_embeddings(),
                  '--targets', 'cwhr', '--output-root', output, '--csv-only')
        runs = sorted((output / 'predictions').rglob('selection.json'))
        self.assertEqual(len(runs), 3)
        seeds = set()
        for marker in runs:
            config = json.loads((marker.parent / 'config.json').read_text())
            seeds.add(config['seed'])
            predictions = pd.read_csv(marker.parent / 'test_predictions.csv')
            self.assertIn('true_label_indices', predictions)
            self.assertGreater(len(pd.read_csv(marker.parent / 'hyperparameter_search.csv')), 1)
        self.assertEqual(seeds, {0, 1, 2})
        metrics = pd.read_csv(output / 'metrics/run_metrics.csv')
        self.assertEqual(set(metrics.seed), {0, 1, 2})

    def test_default_grid_trains_all_eight_hierarchy_levels(self):
        output = self.root / 'hierarchy_probes'
        self.call('embeddings', '--benchmark', self.benchmark, '--embeddings', self.write_embeddings(),
                  '--output-root', output, '--fix-hyperparameters', '--csv-only')
        runs = list((output / 'predictions').rglob('selection.json'))
        self.assertEqual(len(runs), 24)
        settings = [json.loads((marker.parent / 'config.json').read_text()) for marker in runs]
        self.assertEqual({config['target'] for config in settings}, set(scoring.HIERARCHY_TARGETS))
        self.assertEqual({config['seed'] for config in settings}, {0, 1, 2})
        self.assertEqual({config['budget'] for config in settings}, {1.0})
        self.assertEqual({config['probe'] for config in settings}, {'linear'})

    def test_fill_in_up_scores_six_ancestors_with_distinct_provenance(self):
        self.evaluate('--fill-in-up')
        metrics = pd.read_csv(self.output / 'run_metrics.csv')
        self.assertEqual(len(metrics), 21)
        self.assertNotIn('association', set(metrics.target))
        self.assertEqual(set(metrics.loc[metrics.analysis.eq('alliance_rollup'), 'target']),
                         set(scoring.HIERARCHY_TARGETS[:6]))
        for target in scoring.HIERARCHY_TARGETS[:6]:
            destination = self.output / 'filled_in' / target
            predictions = pd.read_csv(destination / 'test_predictions.csv')
            self.assertEqual(set(predictions.predicted_label), {f'{target}_A'})
            report = json.loads((destination / 'metrics.json').read_text())
            self.assertEqual(report['provenance']['derived_from_target'], 'alliance')
            self.assertAlmostEqual(report['metrics']['test']['accuracy'], 4 / 6)
            self.assertEqual(report['metrics']['test']['evaluated_rows'], 6)
            self.assertNotIn('top_5_accuracy', report['metrics']['test'])

    def test_fill_in_up_retains_actual_training_membership(self):
        ids = self.root / 'train.csv'
        pd.DataFrame({'survey_point_id': ['train_000']}).to_csv(ids, index=False)
        self.evaluate('--fill-in-up', '--train-ids', ids)
        report = json.loads((self.output / 'filled_in/group/metrics.json').read_text())
        self.assertEqual(report['provenance']['train_ids'], ['train_000'])
        self.assertEqual(report['metrics']['test']['evaluated_rows'], 4)

    def test_fill_in_up_reports_target_coverage_and_check_writes_nothing(self):
        self.frame.loc[self.frame.SurveyID.eq('test_aa_001'), 'Group'] = None
        self.frame.to_csv(self.benchmark, index=False)
        self.evaluate('--fill-in-up', '--mode', 'check')
        self.assertFalse(self.output.exists())
        self.evaluate('--fill-in-up')
        report = json.loads((self.output / 'filled_in/group/metrics.json').read_text())
        self.assertEqual(report['provenance']['source_prediction_rows'], 6)
        self.assertEqual(report['provenance']['scored_test_rows'], 5)

    def test_fill_in_up_rejects_nonalliance_and_unresolved_ancestors(self):
        with self.assertRaises(SystemExit):
            self.evaluate('--target', 'group', '--fill-in-up')
        self.frame.loc[self.frame.Alliance.eq('A'), 'Group'] = None
        self.frame.to_csv(self.benchmark, index=False)
        with self.assertRaises(SystemExit):
            self.evaluate('--fill-in-up')
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
