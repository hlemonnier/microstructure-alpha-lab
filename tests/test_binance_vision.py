from __future__ import annotations

import hashlib
import http.client
import io
import subprocess
import urllib.error
import urllib.request
import zipfile
from email.message import Message
from pathlib import Path

import pytest

from lob_forge import binance_vision
from lob_forge.binance_vision import (
    VisionObject,
    archive_key,
    dataset_prefix,
    download_key_with_status,
    infer_date_from_key,
    iter_dates,
    url_for_key,
)

KEY = "data/spot/daily/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2024-01-01.zip"


def test_builds_futures_book_depth_key() -> None:
    assert (
        archive_key(
            market="futures/um",
            frequency="daily",
            dataset="bookDepth",
            symbol="btcusdt",
            date_value="2023-01-01",
        )
        == "data/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2023-01-01.zip"
    )


def test_builds_kline_key_with_interval() -> None:
    assert (
        archive_key(
            market="spot",
            frequency="daily",
            dataset="klines",
            symbol="ethusdt",
            interval="1m",
            date_value="2024-01-02",
        )
        == "data/spot/daily/klines/ETHUSDT/1m/ETHUSDT-1m-2024-01-02.zip"
    )


def test_dataset_prefix() -> None:
    assert (
        dataset_prefix(
            market="futures/um",
            frequency="daily",
            dataset="trades",
            symbol="BTCUSDT",
        )
        == "data/futures/um/daily/trades/BTCUSDT/"
    )


def test_date_helpers() -> None:
    assert list(iter_dates("2024-01-01", "2024-01-03")) == [
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
    ]
    assert infer_date_from_key("data/x/BTCUSDT-trades-2024-01-03.zip") == "2024-01-03"


def _zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("trades.csv", "1,2,3\n" * 500)
    return buffer.getvalue()


class _Socket:
    def __init__(self, raw: bytes) -> None:
        self.raw = raw

    def makefile(self, *_: object) -> io.BytesIO:
        return io.BytesIO(self.raw)


def _response(body: bytes, *, sent: int | None = None) -> http.client.HTTPResponse:
    """A real HTTP response whose connection closes after `sent` of the announced body bytes."""
    head = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()
    response = http.client.HTTPResponse(_Socket(head + body[:sent]))  # type: ignore[arg-type]
    response.begin()
    return response


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.invalid", code, "error", Message(), None)


def _serve(monkeypatch: pytest.MonkeyPatch, *answers: http.client.HTTPResponse | Exception) -> list[str]:
    """Answer each request in turn, without a network, and record the requested URLs."""
    queue = list(answers)
    urls: list[str] = []

    def urlopen(url: str, timeout: float) -> http.client.HTTPResponse:
        urls.append(url)
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.delenv(binance_vision.BASE_URL_ENV, raising=False)
    monkeypatch.delenv("LOB_FORGE_DOWNLOAD_BACKEND", raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(binance_vision.time, "sleep", lambda _: None)
    return urls


def _checksum(body: bytes) -> bytes:
    return f"{hashlib.sha256(body).hexdigest()}  archive.zip\n".encode()


def test_base_url_override_applies_to_archives_and_checksums(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = _zip_bytes()
    urls = _serve(monkeypatch, _response(_checksum(body)), _response(body))
    assert url_for_key(KEY) == f"https://data.binance.vision/{KEY}"

    monkeypatch.setenv(binance_vision.BASE_URL_ENV, "https://mirror.invalid/bucket/")
    mirrored = f"https://mirror.invalid/bucket/{KEY}"
    assert VisionObject(KEY, 1, "", "").url == mirrored
    path, verified = download_key_with_status(KEY, tmp_path)
    assert verified and path.read_bytes() == body
    assert urls == [f"{mirrored}.CHECKSUM", mirrored]

    monkeypatch.setenv(binance_vision.BASE_URL_ENV, "")
    assert url_for_key(KEY) == f"https://data.binance.vision/{KEY}"


def test_url_quotes_non_ascii_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(binance_vision.BASE_URL_ENV, raising=False)
    assert url_for_key("data/\u5e01USDT.zip") == "https://data.binance.vision/data/%E5%B8%81USDT.zip"


def test_cut_connection_is_retried_even_without_a_published_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = _zip_bytes()
    urls = _serve(monkeypatch, _http_error(404), _response(body, sent=len(body) // 2), _response(body))
    path, verified = download_key_with_status(KEY, tmp_path)
    assert not verified and path.read_bytes() == body
    assert len(urls) == 3
    assert [item.name for item in path.parent.iterdir()] == [path.name]


def test_server_errors_and_cut_checksums_are_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = _zip_bytes()
    checksum = _checksum(body)
    _serve(
        monkeypatch,
        _http_error(503),
        _response(checksum, sent=20),
        _response(checksum),
        _http_error(503),
        http.client.IncompleteRead(b""),
        _response(body),
    )
    path, verified = download_key_with_status(KEY, tmp_path)
    assert verified and path.read_bytes() == body


def test_missing_archive_is_not_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    urls = _serve(monkeypatch, _response(_checksum(b"x")), _http_error(404))
    with pytest.raises(urllib.error.HTTPError):
        download_key_with_status(KEY, tmp_path)
    assert len(urls) == 2


@pytest.mark.parametrize("published", [True, False])
def test_partial_cached_archive_is_replaced(published: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = _zip_bytes()
    cached = tmp_path / KEY
    cached.parent.mkdir(parents=True)
    cached.write_bytes(body[:100])
    _serve(monkeypatch, _response(_checksum(body)) if published else _http_error(404), _response(body))
    path, verified = download_key_with_status(KEY, tmp_path, checksum_retries=1)
    assert verified is published and path.read_bytes() == body


def test_unusable_checksum_response_keeps_the_cached_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = _zip_bytes()
    cached = tmp_path / KEY
    cached.parent.mkdir(parents=True)
    cached.write_bytes(body)
    _serve(monkeypatch, _response(b"<html>sign in</html>"))
    with pytest.raises(ValueError, match="Unexpected checksum response"):
        download_key_with_status(KEY, tmp_path)
    assert cached.read_bytes() == body


@pytest.mark.parametrize(("exit_code", "calls_expected"), [(18, 2), (22, 1)])
def test_curl_backend_retries_only_a_cut_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int, calls_expected: int
) -> None:
    calls: list[list[str]] = []

    def run(cmd: list[str], *, check: bool) -> None:
        calls.append(cmd)
        output = Path(cmd[cmd.index("--output") + 1])
        output.write_bytes(b"part" if len(calls) == 1 else b"whole")
        if len(calls) == 1:
            raise subprocess.CalledProcessError(exit_code, cmd)

    monkeypatch.setattr(binance_vision.subprocess, "run", run)
    monkeypatch.setattr(binance_vision.time, "sleep", lambda _: None)
    destination = tmp_path / "x.zip"
    if exit_code == 18:
        binance_vision._download_url_curl("https://example.invalid/x.zip", destination)
        assert destination.read_bytes() == b"whole"
    else:
        with pytest.raises(subprocess.CalledProcessError):
            binance_vision._download_url_curl("https://example.invalid/x.zip", destination)
        assert list(tmp_path.iterdir()) == []
    assert len(calls) == calls_expected
