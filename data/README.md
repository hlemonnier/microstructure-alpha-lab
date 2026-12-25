# Market Data Directory

`data/` stores locally downloaded exchange archives and processed feature caches. All subdirectories (`data/raw/`, `data/processed/`, `data/normalized_l2/`) are gitignored and must remain uncommitted so the repository stays lightweight and reproducible.

## Public Market Data Sources

The empirical studies use official historical archives from Binance Vision (`https://data.binance.vision`) with SHA-256 verification against published `.CHECKSUM` files:

- **USD-M Futures Top-of-Book (`futures/um/daily/bookTicker`)**: tick-level best bid/ask quotes with millisecond exchange and event timestamps.
- **USD-M Futures Aggregated Trades (`futures/um/daily/aggTrades`)**: signed aggressive trade flow (`is_buyer_maker`) with exact execution price and quantity.
- **Spot Aggregated Trades (`spot/daily/aggTrades`)**: spot-market trade flow used for causal spot-to-perpetual basis and lead-lag attribution.
- **USD-M Futures One-Minute Bars and Funding (`futures/um/{monthly,daily}/klines`, `futures/um/monthly/fundingRate`)**: used by Studies G and H. The archives of Study G take about 3.6 GB.
- **Other Bars and Open Interest (`spot/monthly/klines`, `futures/um/monthly/indexPriceKlines`, `futures/um/daily/metrics`)**: used by Study H only. It reads about 102,000 archives, one coin at a time, and deletes them once the coin is reduced to its events.

If `data.binance.vision` is not reachable, set `LOB_FORGE_BINANCE_BASE_URL` to another host that serves the same bucket, for example `https://s3-ap-northeast-1.amazonaws.com/data.binance.vision`. Archives and their `.CHECKSUM` files then come from that host, with the same SHA-256 verification.

## Reproducing Datasets Locally

Run the study entry points from the repository root (see [README.md](../README.md) and `configs/study.yaml` for pinned dates and symbols):

```bash
# Fast development-only reproduction (excludes terminal holdout)
make reproduce-fast

# Full multi-day study (development walk-forward + untouched terminal holdout)
make reproduce
```

## Offline Synthetic Fixtures

The small deterministic CSV fixture used by unit tests and CI lives outside `data/` in `examples/fixtures/`. Tests do not require network access or pre-downloaded market archives.
