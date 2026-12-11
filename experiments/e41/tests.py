"""E4.1 contracts: scope, statistics, shifted demand, and public-state isolation."""
import ast
import hashlib
import inspect
import json
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from .adapter import fit_with_demand
from .common import MODULE,SCENARIOS,load_checkpoint
from .demand import CensoredPoissonDemand
from .summarize import mean_ci,summaries,validate_metrics


class E41Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=pd.read_csv(MODULE/"reference/metrics_per_round.csv",float_precision="round_trip")
        cls.small=cls.rows[cls.rows.round_id.le(2)].copy()

    def test_missing_scenario_and_duplicate_rows_rejected(self):
        for frame in [self.small[self.small.scenario_id.ne("S05")],pd.concat([self.small,self.small.iloc[[0]]])]:
            with self.assertRaises(ValueError):
                validate_metrics(frame)

    def test_other_market_cannot_enter(self):
        frame=self.small.copy()
        frame.loc[frame.index[0],"market"]="negative_binomial"
        with self.assertRaises(ValueError):
            validate_metrics(frame)

    def test_ratio_of_means_and_paired_denominator(self):
        frame=self.small.copy()
        for method,profits in [("oracle",[2.,5.]),("naive",[1.,4.])]:
            mask=frame.scenario_id.eq("S01")&frame.group.eq("Overall")&frame.method.eq(method)
            frame.loc[mask,"profit"]=profits
        result=summaries(frame)
        row=result[result.scenario_id.eq("S01")&result.group.eq("Overall")&result.method.eq("naive")&result.metric.eq("profit_ratio")].iloc[0]
        self.assertAlmostEqual(row.value,5/7,places=14)
        self.assertAlmostEqual(row.standard_error,6/49,places=14)

    def test_final_run_normal_ci_is_preserved(self):
        value,se,lo,hi=mean_ci([1.,2.,3.])
        self.assertEqual(value,2.)
        self.assertAlmostEqual(hi-lo,2*1.96/np.sqrt(3),places=14)
        self.assertTrue(np.isnan(mean_ci([1.])[2]))

    def test_shifted_poisson_survival(self):
        model=CensoredPoissonDemand({"algorithm":{"demand_max":50}})
        model.theta=np.array([1.,0.,0.,0.])
        curve=model.survival([[0.,0.,0.]])[0]
        self.assertEqual(curve[0],1.)
        self.assertAlmostEqual(curve[1],1-np.exp(-1),places=14)

    def test_estimator_is_the_last_run_class(self):
        expected=json.loads((MODULE/"reference/last_run_code.json").read_text())["estimator_ast_sha256"]
        text=inspect.getsource(CensoredPoissonDemand)
        actual=hashlib.sha256(ast.dump(ast.parse(text),include_attributes=False).encode()).hexdigest()
        self.assertEqual(actual,expected)

    def test_adapter_uses_private_names_and_keeps_original_code(self):
        # Small fake fit exercises Python's name isolation without changing E0.
        namespace={"SurvivalForest":object}
        exec("def fit(self, data, density_cache=None):\n self._demand_forest=SurvivalForest(500)\n return self\n",namespace)
        original=namespace["fit"]
        class MinimalPipeline:
            reward_mode="censoring_aware"
            fit=original
        model=MinimalPipeline()
        replacement=object()
        with patch("experiments.e41.adapter.PricingPipeline",MinimalPipeline):
            fit_with_demand(model,None,replacement)
        self.assertIs(model._demand_forest,replacement)
        self.assertIs(namespace["SurvivalForest"],object)
        self.assertIs(MinimalPipeline.fit,original)
        self.assertIs(original.__code__,namespace["fit"].__code__)

    def test_corrupt_and_foreign_checkpoint_rejected(self):
        rows=self.rows[self.rows.scenario_id.eq("S01")&self.rows.round_id.eq(1)]
        fit={"success":True,"minimum_domain_rate":0.}
        diagnostics={"cp_full_fit":fit,"cp_oof_fits":[fit,fit,fit]}
        metadata={"scenario_id":"S01","round_id":1,"run_signature":"known"}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"checkpoint.npz"
            np.savez_compressed(path,prices=np.zeros((4,2000)),errors=np.zeros((3,2000)),
                metrics=rows.to_json(orient="records"),diagnostics=json.dumps(diagnostics),metadata=json.dumps(metadata))
            with self.assertRaises(ValueError):
                load_checkpoint(path,"foreign")
            diagnostics["cp_full_fit"]={"success":False,"minimum_domain_rate":0.}
            np.savez_compressed(path,prices=np.zeros((4,2000)),errors=np.zeros((3,2000)),
                metrics=rows.to_json(orient="records"),diagnostics=json.dumps(diagnostics),metadata=json.dumps(metadata))
            with self.assertRaises(ValueError):
                load_checkpoint(path,"known")


if __name__=="__main__":
    unittest.main()
