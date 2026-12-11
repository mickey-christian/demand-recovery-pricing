"""Small contract tests for integration risks, without model training."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from .common import MODULE, load_checkpoint
from .check import check_results
from .summarize import estimate, statistics, validate_metrics, write_outputs


class E3ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=pd.read_csv(MODULE/"reference/metrics_per_round.csv",float_precision="round_trip")
        cls.small=cls.rows[cls.rows.round_id.le(2)].copy()

    def test_all_nine_scenarios_are_required(self):
        with self.assertRaises(ValueError):
            validate_metrics(self.small[self.small.scenario_id.ne("S11")])

    def test_duplicate_or_missing_group_cannot_pass(self):
        for broken in (self.small.iloc[1:],pd.concat([self.small,self.small.iloc[[0]]])):
            with self.assertRaises(ValueError):
                validate_metrics(broken)

    def test_profit_ratio_is_ratio_of_means(self):
        frame=self.small.copy()
        for method,profits in [("oracle",[2.,5.]),("naive",[1.,4.])]:
            mask=frame.scenario_id.eq("S02")&frame.group.eq("Overall")&frame.method.eq(method)
            frame.loc[mask,"profit"]=profits
        summary,_=statistics(frame)
        row=summary[summary.scenario_id.eq("S02")&summary.group.eq("Overall")&summary.method.eq("naive")&summary.metric.eq("profit_ratio")].iloc[0]
        self.assertAlmostEqual(row["mean"],5/7,places=14)
        self.assertAlmostEqual(row.se,6/49,places=14)
        self.assertNotAlmostEqual(row["mean"],(.5+.8)/2,places=5)

    def test_ci_uses_repeat_level_t_uncertainty(self):
        result=estimate(2.,[1.,2.,3.])
        self.assertEqual(result["n_rounds"],3)
        self.assertAlmostEqual(result["se"],1/np.sqrt(3),places=14)
        self.assertAlmostEqual(result["ci95_low"],-.4841377117195456,places=8)
        self.assertAlmostEqual(result["ci95_high"],4.484137711719546,places=8)

    def test_one_round_does_not_fabricate_a_confidence_interval(self):
        result=estimate(2.,[2.])
        self.assertTrue(np.isnan(result["ci95_low"]))
        self.assertTrue(np.isnan(result["ci95_high"]))

    def test_recovery_is_not_unweighted_group_average(self):
        frame=self.small.copy()
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)
            write_outputs(frame,target,{"kind":"unit_test"})
            check_results(target)
            rows=pd.read_csv(target/"metrics_per_round.csv",float_precision="round_trip")
            mask=rows.scenario_id.eq("S11")&rows.round_id.eq(1)&rows.method.eq("censoring_aware")
            part=rows.loc[mask].set_index("group")
            wrong=(part.loc["Low","demand_mae"]+part.loc["High","demand_mae"])/2
            self.assertGreater(abs(wrong-part.loc["Overall","demand_mae"]),1e-4)
            rows.loc[mask&rows.group.eq("Overall"),"demand_mae"]=wrong
            rows.to_csv(target/"metrics_per_round.csv",index=False)
            with self.assertRaises(AssertionError):
                check_results(target)

    def test_corrupt_and_foreign_checkpoints_are_rejected(self):
        selected=self.rows[self.rows.scenario_id.eq("S02")&self.rows.round_id.eq(1)]
        metadata={"scenario_id":"S02","round_id":1,"run_signature":"original"}
        errors=np.zeros((2,2000))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"cell.npz"
            def save(prices):
                np.savez_compressed(path,prices=prices,recovery_errors=errors,
                    metadata=json.dumps(metadata),metrics=selected.to_json(orient="records"))
            save(np.zeros((2000,3)))
            with self.assertRaises(ValueError):
                load_checkpoint(path,"foreign")
            save(np.zeros((1000,3)))
            with self.assertRaises(ValueError):
                load_checkpoint(path,"original")


if __name__=="__main__":
    unittest.main()
