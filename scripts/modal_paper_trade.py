"""Run `paper_trade_rebound.py` on Modal, in Europe because Binance refuses servers in the United States.

One small container ticks every minute until the end time, then nothing is left running. Modal stops a function after
24 hours, so each run hands over to the next one through the state on the volume. Needs `pip install modal`.

  modal run scripts/modal_paper_trade.py::rehearse             one forced trade per coin in 17 minutes
  modal deploy scripts/modal_paper_trade.py
  modal run scripts/modal_paper_trade.py::start --days 31      start the deployed trader
  modal run scripts/modal_paper_trade.py::status               print the results so far and every trade
  modal volume get sol-rebound-paper rule artifacts/paper      fetch the ledger, to compare it with the archives
  modal app stop sol-rebound-paper                             stop early
"""

import json
import time
from pathlib import Path

import modal

NAME = "sol-rebound-paper"
RUN_HOURS = 23.0

app = modal.App(NAME)
image = modal.Image.debian_slim(python_version="3.12").add_local_file(
    Path(__file__).with_name("paper_trade_rebound.py"), "/root/paper_trade_rebound.py"
)
volume = modal.Volume.from_name(NAME, create_if_missing=True)
small = {"image": image, "region": "eu", "cpu": 0.125, "memory": 128}


@app.function(
    **small,
    volumes={"/data": volume},
    timeout=24 * 3_600,
    max_containers=1,
    retries=modal.Retries(max_retries=10, initial_delay=5.0, backoff_coefficient=2.0),
)
def trade(until_ms: int) -> None:
    """A retry or the next run starts from the saved state and keeps the same end time."""
    import paper_trade_rebound as paper

    volume.reload()
    trader = paper.PaperTrader(paper.BinanceFutures(), Path("/data/rule"))
    finished = paper.run(trader, until_ms, pause_ms=int((time.time() + RUN_HOURS * 3_600) * 1000))
    volume.commit()
    if not finished:
        trade.spawn(until_ms)


def _show(folder: Path) -> None:
    import paper_trade_rebound as paper

    print(json.dumps(paper.report(folder, Path(), None), indent=1))
    for record in paper.read_trades(folder):
        print(json.dumps(record))


@app.function(**small, timeout=1_800)
def rehearse() -> None:
    """Buy and sell every coin once, whatever the market does, to test the live path. Writes nothing to the volume."""
    import paper_trade_rebound as paper

    trader = paper.PaperTrader(paper.BinanceFutures(), Path("/tmp/rehearsal"), fall_bps=-1e9)
    paper.run(trader, int(time.time() * 1000) + (paper.HOLD_MINUTES + 3) * paper.MINUTE_MS)
    _show(trader.folder)


@app.function(**small, volumes={"/data": volume}, timeout=300)
def status() -> None:
    _show(Path("/data/rule"))


@app.local_entrypoint()
def start(days: float) -> None:
    until_ms = int((time.time() + days * 86_400) * 1000)
    call = modal.Function.from_name(NAME, "trade").spawn(until_ms)
    print(call.object_id, "ends", time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(until_ms / 1000)))
