import unittest

import app


class RiskPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.app.test_client()
        cls.patient = {
            'male': 0,
            'age': 50,
            'education': 1,
            'currentSmoker': 0,
            'cigsPerDay': 0,
            'BPMeds': 0,
            'prevalentStroke': 0,
            'prevalentHyp': 0,
            'diabetes': 0,
            'totChol': 210,
            'sysBP': 130,
            'diaBP': 80,
            'BMI': 25.5,
            'heartRate': 75,
            'glucose': 82
        }

    def predict(self, patient):
        return self.client.post('/api/predict', json=patient)

    def test_same_inputs_return_same_probability(self):
        first = self.predict(self.patient).get_json()
        second = self.predict(self.patient).get_json()

        self.assertTrue(first['success'])
        self.assertEqual(first['probability'], second['probability'])

    def test_increased_age_changes_score_in_model_direction(self):
        baseline = self.predict(self.patient).get_json()
        older_patient = {**self.patient, 'age': 65}
        older = self.predict(older_patient).get_json()

        self.assertGreater(older['probability'], baseline['probability'])

    def test_missing_and_invalid_inputs_are_rejected(self):
        missing = {key: value for key, value in self.patient.items() if key != 'age'}
        invalid = {**self.patient, 'education': 5}
        non_numeric = {**self.patient, 'age': 'unknown'}

        self.assertEqual(self.predict(missing).status_code, 400)
        self.assertEqual(self.predict(invalid).status_code, 400)
        self.assertEqual(self.predict(non_numeric).status_code, 400)

    def test_probability_metrics_include_brier_score(self):
        metrics = app.global_state['metrics']

        self.assertIn('brier_score', metrics)
        self.assertIn('balanced_accuracy', metrics)
        self.assertIn('test_event_rate', metrics)
        self.assertIn('mean_predicted_risk', metrics)
        self.assertGreaterEqual(metrics['brier_score'], 0)
        self.assertLessEqual(metrics['brier_score'], 1)
        self.assertLess(
            abs(metrics['mean_predicted_risk'] - metrics['test_event_rate']),
            0.05
        )
        self.assertLess(
            metrics['brier_score'],
            metrics['test_event_rate'] * (1 - metrics['test_event_rate'])
        )

    def test_stroke_increases_risk(self):
        baseline = self.predict(self.patient).get_json()
        stroke_patient = {**self.patient, 'prevalentStroke': 1}
        stroke_result = self.predict(stroke_patient).get_json()

        self.assertTrue(baseline['success'])
        self.assertTrue(stroke_result['success'])
        self.assertGreater(
            stroke_result['probability'],
            baseline['probability'],
            "History of stroke must increase cardiovascular risk score"
        )

    def test_smoking_increases_risk_when_yes_and_no_extra_risk_when_no(self):
        baseline = self.predict(self.patient).get_json()

        # Smoker with cigarettes per day
        smoker_patient = {**self.patient, 'currentSmoker': 1, 'cigsPerDay': 20}
        smoker_result = self.predict(smoker_patient).get_json()

        self.assertGreater(
            smoker_result['probability'],
            baseline['probability'],
            "Selecting smoker with cigarettes per day must increase risk score"
        )

        # Non-smoker should not add any extra risk even if cigsPerDay is accidentally passed
        non_smoker_with_cigs = {**self.patient, 'currentSmoker': 0, 'cigsPerDay': 20}
        non_smoker_result = self.predict(non_smoker_with_cigs).get_json()

        self.assertEqual(
            non_smoker_result['probability'],
            baseline['probability'],
            "Selecting 'No' for currentSmoker must not add any extra smoking risk"
        )

    def test_risk_level_classification_matches_thresholds(self):
        # Low risk test (< 15%)
        low_res = self.predict(self.patient).get_json()
        self.assertLess(low_res['percentage_val'], 15.0)
        self.assertEqual(low_res['risk_level'], 'Low Risk')

        # High risk test (>= 30%)
        high_patient = {
            **self.patient,
            'age': 68,
            'sysBP': 190,
            'diaBP': 110,
            'prevalentStroke': 1,
            'diabetes': 1,
            'glucose': 200,
            'currentSmoker': 1,
            'cigsPerDay': 30
        }
        high_res = self.predict(high_patient).get_json()
        self.assertGreaterEqual(high_res['percentage_val'], 30.0)
        self.assertEqual(high_res['risk_level'], 'High Risk')


if __name__ == '__main__':
    unittest.main()
