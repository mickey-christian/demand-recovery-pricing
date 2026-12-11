"""Inject CP recovery into the original fit function without editing or patching E0.

Original v4 hard-codes the SurvivalForest constructor inside PricingPipeline.fit.
The last E4.1 run added a demand_model argument to that shared function. This
adapter supplies the same dependency in a private copy of its name dictionary.
The exact original fit bytecode, all downstream methods, and every public module
global remain unchanged. No global monkey-patch or copied DR implementation is
used. The base-file hash check pins the function this adapter supports.
"""
from types import FunctionType

from pricing_sim.api import check_inputs, check_prices
from pricing_sim.learning import PricingPipeline

from .demand import CensoredPoissonDemand


def fit_with_demand(pipeline, train, demand, density_cache=None):
    if pipeline.reward_mode != "censoring_aware":
        raise ValueError("A demand replacement only applies to the censoring-aware pipeline")
    original = PricingPipeline.fit
    public_constructor = original.__globals__["SurvivalForest"]
    calls = []

    def construct_demand(*args, **kwargs):
        calls.append(1)
        return demand

    private_names = dict(original.__globals__)
    private_names["SurvivalForest"] = construct_demand
    private_fit = FunctionType(original.__code__, private_names, original.__name__,
                               original.__defaults__, original.__closure__)
    private_fit.__kwdefaults__ = original.__kwdefaults__
    result = private_fit(pipeline, train, density_cache=density_cache)
    if len(calls) != 1 or result._demand_forest is not demand:
        raise RuntimeError("The original v4 demand-model construction contract changed")
    if original.__globals__["SurvivalForest"] is not public_constructor or PricingPipeline.fit is not original:
        raise RuntimeError("Shared E0 state changed during demand injection")
    return result


class CensoredPoissonDR:
    """The last-run CP estimator followed by the unchanged shared Q/DR pipeline."""
    name = "censored_poisson"

    def fit(self, train, config, seed, *, density_cache=None):
        check_inputs(train=train)
        self.demand = CensoredPoissonDemand(config)
        self.pipeline = PricingPipeline(config, "censoring_aware", seed)
        fit_with_demand(self.pipeline, train, self.demand, density_cache)
        self.diagnostics = {**self.pipeline.diagnostics, "censored_poisson_fit": self.demand.diagnostics}
        return self

    def predict_price(self, test):
        check_inputs(test=test)
        values = self.pipeline.predict_price(test.x1.to_numpy(), test.x2.to_numpy(), test.inventory.to_numpy())
        return check_prices(values, len(test))

    def predict_censored_demand(self, observed):
        check_inputs(train=observed)
        return self.pipeline.predict_censored_demand(observed)
