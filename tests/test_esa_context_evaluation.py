"""Long background alarms must not masquerade as clean event detections."""

import unittest
import numpy as np
import pandas as pd

from esa_context_evaluation import event_background


class BackgroundDiagnosticTests(unittest.TestCase):
    def fixture(self):
        index = pd.date_range("2020-01-01", periods=600, freq="5min", tz="UTC")
        frame = pd.DataFrame({"anomaly": False, "rare": False}, index=index)
        frame.loc[index[400:410], "anomaly"] = True
        events = pd.DataFrame({"ID": ["fault"], "Category": ["Anomaly"],
                               "StartTime": [index[400]], "EndTime": [index[409]]})
        return frame, events

    def test_permanent_alarm_is_standard_hit_but_not_low_background_hit(self):
        frame, events = self.fixture()
        result = event_background(frame, np.ones(len(frame), dtype=bool), events).iloc[0]
        self.assertTrue(result.interval_detected)
        self.assertEqual(result.prior_ordinary_alert_fraction, 1.)
        self.assertFalse(result.low_background_detected)

    def test_new_fault_alert_has_clean_background(self):
        frame, events = self.fixture(); alerts = np.zeros(len(frame), dtype=bool); alerts[401] = True
        result = event_background(frame, alerts, events).iloc[0]
        self.assertTrue(result.low_background_detected)
        self.assertEqual(result.prior_ordinary_alert_fraction, 0.)

    def test_short_history_is_not_counted_as_clean(self):
        frame, events = self.fixture(); frame = frame.iloc[350:]
        result = event_background(frame, np.ones(len(frame), dtype=bool), events).iloc[0]
        self.assertFalse(result.background_available)
        self.assertFalse(result.low_background_detected)


if __name__ == "__main__":
    unittest.main()
