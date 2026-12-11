"""E0 baseline, paper-faithful censoring convention.

Convention (paper §3.1.2):  Δ = 1(D ≤ Y).  A tie D = Y counts as a fully
observed demand, so Δ = 0 ⇔ D > Y, and the recovery target is
E[D | X,P,Δ = 0] = E[D | D > Y] — which is exactly what Lemma 4's
S + ∫ H(t)/H(S) dt computes.
"""
__version__ = "1.0.0"
