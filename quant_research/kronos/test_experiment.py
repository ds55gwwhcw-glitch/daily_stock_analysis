import unittest

import numpy as np
import pandas as pd

from quant_research.kronos import experiment as e


class ContractTests(unittest.TestCase):
    def raw(self):
        d = pd.date_range("2026-06-01", periods=6)
        return pd.DataFrame({"date": d, "open": 10., "high": 11., "low": 9.,
                             "close": 10., "volume": 100., "amount": 1000.})

    def test_future_values_never_enter_model(self):
        raw = self.raw()
        signal = raw.date.iloc[3]
        first = e.prepare_history(raw, signal, 3)
        raw.loc[raw.date > signal, e.FIELDS] = np.nan
        second = e.prepare_history(raw, signal, 3)
        pd.testing.assert_frame_equal(first[0], second[0])
        self.assertEqual(second[1].iloc[-1], signal)
        self.assertEqual(len(second[0]), 3)

    def test_stale_and_invalid_history_are_rejected(self):
        raw = self.raw()
        self.assertIsNone(e.prepare_history(raw, raw.date.max() + pd.Timedelta(days=1), 3))
        raw.loc[5, "high"] = 1
        self.assertIsNone(e.prepare_history(raw, raw.date.max(), 3))

    def test_cohort_does_not_use_future_returns(self):
        raw = self.raw()
        group = pd.DataFrame({"code": ["a", "b", "c"], e.LABEL: [1., 2., 3.]})
        cfg = {"seed": 1, "cohort_size": 2, "lookback": 3}
        a, _, _ = e.cohort(group, lambda _: raw, raw.date.max(), cfg)
        group[e.LABEL] = np.nan
        b, _, _ = e.cohort(group, lambda _: raw, raw.date.max(), cfg)
        self.assertEqual(a.code.tolist(), b.code.tolist())

    def test_forecast_uses_open_to_open_horizon(self):
        class Predictor:
            def predict(self, **kwargs):
                self.kwargs = kwargs
                return pd.DataFrame({"open": [10., 11.]})
        p = Predictor()
        raw = self.raw()
        dates = pd.Series(pd.date_range("2026-06-07", periods=2))
        self.assertAlmostEqual(e.forecast_return(p, e.prepare_history(raw, raw.date.max(), 3), dates, 3), .1)
        self.assertEqual(p.kwargs["pred_len"], 2)
        self.assertLess(p.kwargs["x_timestamp"].max(), dates.min())

    def test_three_arms_and_costs(self):
        g = pd.DataFrame({"code": [str(i) for i in range(20)], "score_A": range(20),
                          "score_B": range(19, -1, -1), e.LABEL: [.01] * 20,
                          "blocked_buy_proxy": False, "blocked_exit_mark_proxy": False})
        rows, picks, _ = e.compare_period(g, {})
        self.assertEqual(set(picks), set("ABC"))
        self.assertFalse(picks["A"] & picks["B"])
        self.assertAlmostEqual(rows[0]["net_return_proxy"], .01 - e.wf.BUY_COST - e.wf.SELL_COST)
        repeat, _, _ = e.compare_period(g, picks)
        self.assertEqual(repeat[0]["turnover"], 0.)
        g.loc[1, e.LABEL] = np.nan
        with self.assertRaises(RuntimeError):
            e.compare_period(g, {})

    def test_drawdown_includes_initial_equity(self):
        rows = pd.DataFrame({"arm": ["A", "A"], "net_return_proxy": [-.1, .1],
                             "turnover": [1., .5], "rank_ic_proxy": [0., .1]})
        result = e.summarize(rows, 1000000)["A"]
        self.assertAlmostEqual(result["max_month_end_drawdown_proxy"], -.1)
        self.assertAlmostEqual(result["ending_equity_proxy"], 990000)


if __name__ == "__main__":
    unittest.main()
