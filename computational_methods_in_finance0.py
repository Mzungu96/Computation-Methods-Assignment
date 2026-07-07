import numpy as np
from scipy.stats import norm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN_BIAS_CHECK = True


def black_scholes(S0, K, r, sigma, T):
    """Analytical Black-Scholes call/put prices and d2 (for the digital)."""
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    put = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    return call, put, d2


def mc_stats(discounted_payoffs):
    """Monte Carlo estimate and standard error from per-path samples."""
    M = discounted_payoffs.size
    V = discounted_payoffs.mean()
    SE = discounted_payoffs.std(ddof=1) / np.sqrt(M)
    return V, SE


# ======================================================================
# Exercise 1: European call & put via EXACT GBM; put-call parity check
# ======================================================================
def exercise1():
    S0, K, r, sigma, T = 100.0, 100.0, 0.05, 0.2, 1.0
    C_BS, P_BS, _ = black_scholes(S0, K, r, sigma, T)
    parity = S0 - K * np.exp(-r * T)
    disc = np.exp(-r * T)
    print("=" * 70)
    print("EXERCISE 1  (seed 42)")
    print(f"BS call = {C_BS:.4f}, BS put = {P_BS:.4f}, "
          f"S0 - K e^-rT = {parity:.4f}\n")

    rng = np.random.default_rng(42)
    header = (f"{'M':>8} {'C_hat':>8} {'SE_C':>7} {'P_hat':>8} {'SE_P':>7} "
              f"{'parity dev':>10} {'2*SE_diff':>9} {'pass':>5}")
    print(header)
    for M in [10**3, 10**4, 10**5, 10**6]:
        # Exact GBM terminal value: no discretisation error.
        Z = rng.standard_normal(M)
        ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

        Xc = disc * np.maximum(ST - K, 0.0)   # discounted call payoffs
        Xp = disc * np.maximum(K - ST, 0.0)   # discounted put payoffs
        C, SEc = mc_stats(Xc)
        P, SEp = mc_stats(Xp)

        # Parity test: call and put share the SAME paths, so the correct
        # SE is that of the per-path DIFFERENCE, not a combination of the
        # two individual SEs.
        _, SEd = mc_stats(Xc - Xp)
        dev = abs(C - P - parity)
        print(f"{M:>8} {C:>8.4f} {SEc:>7.4f} {P:>8.4f} {SEp:>7.4f} "
              f"{dev:>10.4f} {2*SEd:>9.4f} {str(dev < 2*SEd):>5}")

    print("\nConvergence: M x1000 => SE should shrink by sqrt(1000) ~ 31.6.")
    print("Observed call SE: 0.4483 -> 0.0147, a factor of ~30.5.\n")


# ======================================================================
# Exercise 2: Euler-scheme convergence study with COMMON RANDOM NUMBERS
# ======================================================================
# Design: Brownian increments are generated once on the finest grid
# (m = 1000) and AGGREGATED into blocks for coarser grids, so every m is
# driven by the same Brownian paths. Shared sampling noise then cancels
# when comparing across m; differences reflect discretisation, not luck.
# Sample sizes M are nested prefixes of the same run.
def exercise2():
    S0, K, r, sigma, T = 100.0, 100.0, 0.05, 0.2, 1.0
    V_BS, _, _ = black_scholes(S0, K, r, sigma, T)
    disc = np.exp(-r * T)
    print("=" * 70)
    print(f"EXERCISE 2  (seed 2027)   V_BS = {V_BS:.4f}\n")

    m_fine = 1000
    ms = [10, 50, 100, 500, 1000]
    M_total, batch = 100_000, 10_000        # batches keep memory modest
    rng = np.random.default_rng(2027)

    payoffs = {m: [] for m in ms}
    for _ in range(M_total // batch):
        # Brownian increments on the finest grid, one row per path.
        dW = rng.standard_normal((batch, m_fine)) * np.sqrt(T / m_fine)
        for m in ms:
            blk = m_fine // m
            # Aggregate fine increments into the coarse grid's increments.
            dWm = dW.reshape(batch, m, blk).sum(axis=2)
            dt = T / m
            S = np.full(batch, S0)
            for k in range(m):
                # STANDARD (non-log) Euler: weak order 1 => O(dt) bias.
                S = S * (1 + r * dt + sigma * dWm[:, k])
            payoffs[m].append(disc * np.maximum(S - K, 0.0))
    for m in ms:
        payoffs[m] = np.concatenate(payoffs[m])

    print("Part 1: fix m = 100, vary M (nested prefixes). "
          "SE*sqrt(M) should be ~constant.")
    X = payoffs[100]
    for M in [10**2, 10**3, 10**4, 10**5]:
        V, SE = mc_stats(X[:M])
        print(f"  M={M:>7}  V={V:.4f}  SE={SE:.4f}  "
              f"|err|={abs(V - V_BS):.4f}  SE*sqrtM={SE*np.sqrt(M):.2f}")

    print("\nPart 2: fix M = 1e5, vary m (common paths across m).")
    V_fine, _ = mc_stats(payoffs[1000])
    for m in ms:
        V, SE = mc_stats(payoffs[m])
        drift = "  ---  " if m == 1000 else f"{V - V_fine:+.4f}"
        print(f"  m={m:>5}  V={V:.4f}  SE={SE:.4f}  "
              f"V-V_BS={V - V_BS:+.4f}  V(m)-V(1000)={drift}")
    print("  -> All rows share ~+0.06 sampling noise; the LAST column")
    print("     differences it out and exposes the O(dt) bias signature.")

    print("\nPart 3: error grid |V - V_BS| over (M, m):")
    print("          " + "".join(f"m={m:<9}" for m in ms))
    for M in [10**2, 10**3, 10**4, 10**5]:
        row = f"  M={M:<7}"
        for m in ms:
            row += f"{abs(payoffs[m][:M].mean() - V_BS):<10.4f}"
        print(row)

    print("\nPart 4: optimal allocation for budget C = 1e7 (Euler, gamma=1)")
    print("  MSE = O(m^-2) + O(m/C)  =>  m* = C^(1/3),  M* = C^(2/3).")
    m_star, M_star = 215, 46_416
    dt = T / m_star
    S = np.full(M_star, S0)
    for _ in range(m_star):
        S = S * (1 + r * dt + sigma * np.sqrt(dt) * rng.standard_normal(M_star))
    V, SE = mc_stats(disc * np.maximum(S - K, 0.0))
    print(f"  m*={m_star}, M*={M_star}: V={V:.4f}  SE={SE:.4f}  "
          f"|err|={abs(V - V_BS):.4f}\n")


# ----------------------------------------------------------------------
# Exercise 2 (supplement): high-precision bias verification, M = 2e7.
# At M = 1e5 the SE (~0.047) is ~3x larger than the Euler bias, so the
# bias is invisible there. Pushing SE down to ~0.003 resolves it.
# ----------------------------------------------------------------------
def exercise2_bias_check():
    S0, K, r, sigma, T = 100.0, 100.0, 0.05, 0.2, 1.0
    V_BS, _, _ = black_scholes(S0, K, r, sigma, T)
    disc = np.exp(-r * T)
    print("=" * 70)
    print("EXERCISE 2 -- bias check  (seed 2026, M = 2e7 per m)\n")

    rng = np.random.default_rng(2026)
    M, batches = 20_000_000, 4

    for m in [5, 10, 25, 50]:
        dt = T / m
        tot, tot2, n = 0.0, 0.0, 0
        for _ in range(batches):
            Mb = M // batches
            S = np.full(Mb, S0)
            for _ in range(m):
                S = S * (1 + r * dt
                         + sigma * np.sqrt(dt) * rng.standard_normal(Mb))
            X = disc * np.maximum(S - K, 0.0)
            tot += X.sum()
            tot2 += (X * X).sum()
            n += Mb
        mu = tot / n
        se = np.sqrt((tot2 / n - mu * mu) / n)
        print(f"  m={m:>3}: V={mu:.5f}  SE={se:.5f}  "
              f"bias = {mu - V_BS:+.5f}  ({(mu - V_BS)/se:+.1f} SE)")
    print("  -> Bias is real, negative, and shrinks ~proportionally to dt,")
    print("     as the weak order-1 property of Euler predicts.\n")


# ======================================================================
# Exercise 3: digital call vs vanilla call (exact GBM)
# ======================================================================
def exercise3():
    S0, K, r, sigma, T = 5.0, 5.0, 0.06, 0.3, 1.0
    disc = np.exp(-r * T)
    C_BS, _, d2 = black_scholes(S0, K, r, sigma, T)
    V_dig = disc * norm.cdf(d2)
    print("=" * 70)
    print("EXERCISE 3  (seed 7)")
    print(f"d2 = {d2:.4f},  Phi(d2) = {norm.cdf(d2):.5f},  "
          f"V_dig = {V_dig:.5f}")
    print(f"Vanilla BS benchmark for the SAME parameters: {C_BS:.4f}")
    print("(Slide 14 quotes 0.6853, which does not match these inputs.)\n")

    rng = np.random.default_rng(7)
    Ms = [10**3, 10**4, 10**5, 10**6]
    dV, dSE, cV, cSE = [], [], [], []
    print(f"{'M':>8} | {'digital V':>9} {'SE':>8} {'|err|':>8} | "
          f"{'vanilla V':>9} {'SE':>7} {'|err|':>7}")
    for M in Ms:
        Z = rng.standard_normal(M)
        ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
        Xd = disc * (ST > K).astype(float)       # Bernoulli payoff
        Xc = disc * np.maximum(ST - K, 0.0)      # unbounded payoff
        Vd, SEd = mc_stats(Xd)
        Vc, SEc = mc_stats(Xc)
        dV.append(Vd); dSE.append(SEd); cV.append(Vc); cSE.append(SEc)
        print(f"{M:>8} | {Vd:>9.5f} {SEd:>8.5f} {abs(Vd - V_dig):>8.5f} | "
              f"{Vc:>9.4f} {SEc:>7.4f} {abs(Vc - C_BS):>7.4f}")

    # Variance mechanism: digital is Bernoulli with p = Phi(d2) ~ 0.52
    p = norm.cdf(d2)
    sd_dig = disc * np.sqrt(p * (1 - p))
    print(f"\nTheoretical digital per-sample SD = e^-rT sqrt(p(1-p)) "
          f"= {sd_dig:.4f}  (CV ~ {sd_dig/V_dig:.2f})")
    print(f"Empirical vanilla per-sample SD ~ {cSE[-1]*np.sqrt(Ms[-1]):.2f}  "
          f"(CV ~ {cSE[-1]*np.sqrt(Ms[-1])/C_BS:.2f})")

    # ---- Part 4: convergence plot with 95% CI bands -------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    Ma = np.array(Ms, float)
    for v, s, bench, lbl, col in [
        (np.array(dV), np.array(dSE), V_dig, "Digital call", "tab:blue"),
        (np.array(cV), np.array(cSE), C_BS, "Vanilla call", "tab:orange"),
    ]:
        ax.plot(Ma, v, "o-", color=col, label=f"{lbl} MC estimate")
        ax.fill_between(Ma, v - 1.96 * s, v + 1.96 * s, color=col, alpha=0.2)
        ax.axhline(bench, color=col, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Number of samples M (log scale)")
    ax.set_ylabel("Price estimate")
    ax.set_title("MC convergence with 95% confidence bands")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("ex3_convergence.png", dpi=150)
    print("\nPlot saved to ex3_convergence.png")

    # Convenience: print the coordinates used by the pgfplots figure in
    # the LaTeX document, so re-running with a new seed makes updating
    # the .tex a copy-paste job.
    print("\npgfplots coordinates (estimate) and CI band corners:")
    for name, v, s in [("digital", dV, dSE), ("vanilla", cV, cSE)]:
        est = " ".join(f"({M:.0e},{vi:.5f})" for M, vi in zip(Ms, v))
        top = " ".join(f"({M:.0e},{vi + 1.96*si:.5f})"
                       for M, vi, si in zip(Ms, v, s))
        bot = " ".join(f"({M:.0e},{vi - 1.96*si:.5f})"
                       for M, vi, si in zip(Ms[::-1], v[::-1], s[::-1]))
        print(f"  {name} estimate: {est}")
        print(f"  {name} band:     {top}  then reversed lower: {bot}")


if __name__ == "__main__":
    exercise1()
    exercise2()
    if RUN_BIAS_CHECK:
        exercise2_bias_check()
    exercise3()