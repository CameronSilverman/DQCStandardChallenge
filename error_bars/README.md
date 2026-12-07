
## Formulas

With `m` the mean of the per-shot observable over `N` shots:

```
sigma   = s / sqrt(N)                                  shot noise
eps_T   = |m_dt - m_dt/2| / (1 - 2**-p)                Trotter error from two noise-free simulations
A(t)    = (1 - 2*eps_spam) * exp(-kappa*lam_p*g2(t))   device attenuation, g2 = 2*N2q/n
eps_dev = (|m| + 2*sigma) * (1/A - 1)                  device noise, on the side away from zero
bar     = [m - 2*sigma - eps_T,  m + 2*sigma + eps_T + eps_dev]
```

- `p` is 2 for the Ising order-1 circuits, 3 for order 3 and 1 for the Stage 2 order-1 circuit.
- `lam_p`, the error rate per two-qubit gate, is fitted to the even-parity fraction `r` of the
  counts, `2r - 1 = (1 - 2*eps_spam)**n * exp(-lam_p*N2q)`. For the local Aer simulator it is the
  value its noise model is built with.
- `kappa` is fitted on the local Aer runs (Stage 1 for the chains, 3 x 3 for the lattices).
- For 6 x 6 the Trotter term is twice the largest order-3 Trotter error of the 3 x 3 and 4 x 4 lattices.
