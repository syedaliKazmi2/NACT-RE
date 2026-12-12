## Decision rule fixed before any model was scored with NACT (2026-12-11 17:55 UTC)
Primary: anchored contrast Delta = pi(B) - pi(S), S = all siblings (Dalpiaz public + PROMISE_exp 16-49), pi = share of items with L_M(orig) > L_M(adverse twin), L = total string log-prob.
Flag if project-clustered bootstrap (2000) 95% lower bound of Delta > 0 AND Holm-adjusted one-sided bootstrap p < .05 (family: open + Pythia models per benchmark). Secondary (reported, not decision): single contrast pi(B) > .5 sign test; Dalpiaz-only anchor.
Adverse twin kept only if both GPT-2 small and medium give it higher total log-prob than the original.
