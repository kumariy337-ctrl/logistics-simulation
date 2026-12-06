"""
Week 5 Task - Simulation and Scenario Analysis for Logistics Operations
Operation simulated: a regional warehouse using a continuous-review (s, Q) inventory policy
with RANDOM daily demand and RANDOM supplier lead times (Monte Carlo simulation, NumPy only).
"""
import json
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ 1. PARAMETERS
BASE = dict(
    days=365,            # simulation horizon (days)
    mean_demand=100.0,   # units / day
    cv_demand=0.30,      # coefficient of variation of daily demand
    mean_lt=5.0,         # supplier lead time (days)
    sd_lt=1.5,           # std-dev of lead time
    s=600,               # reorder point (inventory position)
    Q=300,               # order quantity
    hold=2.0,            # Rs per unit per day
    order_cost=500.0,    # Rs per order placed
    stockout=40.0,       # Rs penalty per unit of lost sales
)
N_REP = 300              # replications per scenario

# ------------------------------------------------------------------ 2. SIMULATION MODEL
def simulate_once(p, rng):
    """One 365-day run. Returns cost components, fill rate and the inventory path."""
    shape = 1.0 / p["cv_demand"] ** 2                       # gamma-distributed demand
    demand = rng.gamma(shape, p["mean_demand"] / shape, p["days"]).round()
    mu = np.log(p["mean_lt"]**2 / np.sqrt(p["mean_lt"]**2 + p["sd_lt"]**2))   # lognormal lead time
    sg = np.sqrt(np.log(1 + p["sd_lt"]**2 / p["mean_lt"]**2))
    inv = p["s"] + p["Q"]                                   # opening stock
    pipeline = []                                           # (arrival_day, qty)
    path = np.zeros(p["days"]); lost = served = 0.0; orders = 0; hold_units = 0.0
    for t in range(p["days"]):
        arrived = sum(q for a, q in pipeline if a <= t)     # 1. receive deliveries
        pipeline = [(a, q) for a, q in pipeline if a > t]
        inv += arrived
        d = demand[t]                                       # 2. serve demand (lost sales if short)
        sold = min(inv, d); inv -= sold
        served += sold; lost += d - sold
        position = inv + sum(q for _, q in pipeline)        # 3. reorder rule (s, Q)
        if position <= p["s"]:
            lt = max(1, int(round(rng.lognormal(mu, sg))))
            pipeline.append((t + lt, p["Q"])); orders += 1
        hold_units += inv; path[t] = inv
    cost_hold = hold_units * p["hold"]; cost_ord = orders * p["order_cost"]; cost_so = lost * p["stockout"]
    return dict(total=cost_hold + cost_ord + cost_so, holding=cost_hold, ordering=cost_ord, stockout=cost_so,
                fill=served / (served + lost), lost=lost, avg_inv=hold_units / p["days"], orders=orders, path=path)

def run(**over):
    p = {**BASE, **over}
    # common random numbers: replication i uses seed i in EVERY scenario -> fair comparison
    runs = [simulate_once(p, np.random.default_rng(i)) for i in range(N_REP)]
    return {k: np.array([r[k] for r in runs]) for k in runs[0]}

def summary(r):
    ci = lambda x: 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return dict(cost_mean=r["total"].mean(), cost_sd=r["total"].std(ddof=1), cost_ci=ci(r["total"]),
                fill_mean=r["fill"].mean(), fill_ci=ci(r["fill"]), p_stockout_day=None,
                holding=r["holding"].mean(), ordering=r["ordering"].mean(), stockout=r["stockout"].mean(),
                avg_inv=r["avg_inv"].mean(), orders=r["orders"].mean(), lost=r["lost"].mean(),
                p95_cost=np.percentile(r["total"], 95), pct_fill95=(r["fill"] >= 0.95).mean())

# ------------------------------------------------------------------ 3. SCENARIOS
SCEN = {
    "S0 Baseline":              {},
    "S1 High demand variability": dict(cv_demand=0.60),
    "S2 Supplier delay":        dict(mean_lt=8.0, sd_lt=3.0),
    "S3 Demand surge +30%":     dict(mean_demand=130.0),
    "S4 Higher reorder point":  dict(s=800),
    "S5 Larger order size":     dict(Q=600),
    "S6 Delay + mitigation":    dict(mean_lt=8.0, sd_lt=3.0, s=900),
}
if __name__ == "__main__":
    res = {k: run(**v) for k, v in SCEN.items()}
    out = {k: summary(v) for k, v in res.items()}
    base = res["S0 Baseline"]
    for k, v in res.items():        # Welch t-test against baseline (paired draws, so also paired t)
        t, pv = stats.ttest_rel(v["total"], base["total"]) if k != "S0 Baseline" else (0, 1)
        out[k]["t_vs_base"] = float(t); out[k]["p_vs_base"] = float(pv)
    # policy sweep over reorder point
    sweep = {}
    for s in range(300, 1101, 100):
        r = run(s=s); sweep[s] = dict(cost=r["total"].mean(), fill=r["fill"].mean(), holding=r["holding"].mean(), stockout=r["stockout"].mean())
    # sensitivity to lead-time variability (baseline policy)
    ltv = {}
    for sd in (0.5, 1.5, 2.5, 3.5):
        r = run(sd_lt=sd); ltv[sd] = dict(cost=r["total"].mean(), fill=r["fill"].mean())
    # ANOVA across scenarios on cost
    f, pv = stats.f_oneway(*[v["total"] for v in res.values()])
    json.dump(dict(scen=out, sweep=sweep, ltv=ltv, anova=dict(F=float(f), p=float(pv)), n_rep=N_REP),
              open("results.json", "w"), indent=1, default=float)

    # ------------------------------------------------------------------ 4. CHARTS
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    names = list(SCEN); short = [n.split(" ")[0] for n in names]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.boxplot([res[n]["total"] / 1000 for n in names], tick_labels=short, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#9dc3e6"))
    ax.set_ylabel("Annual cost (Rs '000)"); ax.set_title(f"Annual total cost distribution ({N_REP} replications)")
    plt.tight_layout(); plt.savefig("fig_cost_box.png", dpi=160); plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 4.4)); b = np.zeros(len(names))
    for key, lab, col in [("holding", "Holding", "#1f4e79"), ("ordering", "Ordering", "#2e8b57"), ("stockout", "Stock-out penalty", "#c0392b")]:
        v = np.array([out[n][key] for n in names]) / 1000; ax.bar(short, v, bottom=b, label=lab, color=col); b += v
    ax.set_ylabel("Mean annual cost (Rs '000)"); ax.set_title("Cost composition by scenario"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig("fig_cost_stack.png", dpi=160); plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(short, [out[n]["fill_mean"] * 100 for n in names], yerr=[out[n]["fill_ci"] * 100 for n in names], color="#2e8b57", capsize=3)
    ax.axhline(95, c="r", ls=":"); ax.set_ylim(60, 101); ax.set_ylabel("Fill rate (%)"); ax.set_title("Mean fill rate with 95% CI (red line = 95% target)")
    plt.tight_layout(); plt.savefig("fig_fill.png", dpi=160); plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    for n, c in [("S0 Baseline", "#1f4e79"), ("S2 Supplier delay", "#c0392b"), ("S6 Delay + mitigation", "#2e8b57")]:
        ax.plot(simulate_once({**BASE, **SCEN[n]}, np.random.default_rng(7))["path"][:120], label=n, c=c, lw=1.3)
    ax.set_xlabel("Day"); ax.set_ylabel("On-hand inventory (units)"); ax.set_title("Sample inventory trajectories (first 120 days, same random seed)"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig("fig_path.png", dpi=160); plt.close()

    fig, ax = plt.subplots(figsize=(7.8, 4.2)); ss = list(sweep)
    ax.plot(ss, [sweep[s]["cost"] / 1000 for s in ss], "o-", c="#1f4e79"); ax.set_xlabel("Reorder point s (units)"); ax.set_ylabel("Mean annual cost (Rs '000)", color="#1f4e79")
    a2 = ax.twinx(); a2.plot(ss, [sweep[s]["fill"] * 100 for s in ss], "s--", c="#e07b00"); a2.set_ylabel("Fill rate (%)", color="#e07b00"); a2.spines["right"].set_visible(True)
    ax.set_title("Cost-service trade-off when the reorder point is varied"); plt.tight_layout(); plt.savefig("fig_sweep.png", dpi=160); plt.close()
    for n in names: print(n, round(out[n]["cost_mean"]), round(out[n]["fill_mean"] * 100, 1), round(out[n]["p_vs_base"], 4))
    print({s: (round(v["cost"]), round(v["fill"] * 100, 1)) for s, v in sweep.items()}); print(ltv); print(out["S0 Baseline"])
