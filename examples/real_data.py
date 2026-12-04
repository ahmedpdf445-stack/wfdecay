"""Walk-forward diagnostics on real ETF prices (Yahoo Finance, unofficial endpoint).
Run: python examples/real_data.py > docs/RESULTS.txt"""
from wfdecay import sma_crossover_grid, momentum_grid, decay_report, cadence_scan
from wfdecay.cli import fetch, format_report

for t in ("SPY", "EEM", "GLD"):
    px = fetch(t, "20y")
    print("#" * 78); print(f"{t}  {px.index[0].date()} -> {px.index[-1].date()}  ({len(px)} days)"); print("#" * 78)
    for name, g in (("SMA crossover grid", sma_crossover_grid(px)), ("Momentum grid", momentum_grid(px))):
        print(f"\n--- {name}, rolling 504-day train, 63-day test, 1 bp cost ---")
        print(format_report(decay_report(g, 504, 63)))
    print("\n--- Retraining cadence, SMA grid ---")
    print(cadence_scan(sma_crossover_grid(px), 504).round(3).to_string(index=False))
    px_bh = px.pct_change().dropna()
    print(f"\nBuy and hold over the same sample: Sharpe {px_bh.mean()/px_bh.std()*252**.5:.2f}")
    print()
