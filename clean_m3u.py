from __future__ import annotations

import argparse
import concurrent.futures
import csv
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

try:
    import requests
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: requests. Install it with: py -m pip install requests"
    ) from exc


# --- DEFAULTS ---
DEFAULT_INPUT = "v2.m3u"
DEFAULT_OUTPUT = "clean_playlist.m3u"
DEFAULT_DEAD_OUTPUT = "dead_playlist.m3u"
DEFAULT_REPORT = "playlist_check_report.csv"
DEFAULT_TIMEOUT = 8.0
DEFAULT_WORKERS = 20
DEFAULT_RETRIES = 1
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"
)

URL_RE = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
ATTRIBUTE_RE = re.compile(r'([\w.-]+)="([^"]*)"')
RETRY_STATUSES = {429, 500, 502, 503, 504}
PLAYLIST_READ_LIMIT = 512 * 1024
PROBE_BYTES = 2048
HLS_URI_PROBE_LIMIT = 3
THREAD_LOCAL = threading.local()


@dataclass
class PlaylistEntry:
    index: int
    lines: list[str]
    url: str

    @property
    def name(self) -> str:
        for line in self.lines:
            if line.startswith("#EXTINF"):
                return line.rsplit(",", 1)[-1].strip() or f"Stream {self.index}"
        return f"Stream {self.index}"


@dataclass
class Playlist:
    header: str
    global_lines: list[str]
    entries: list[PlaylistEntry]


@dataclass
class ProbeResult:
    entry: PlaylistEntry
    live: bool
    reason: str
    http_status: Optional[int] = None
    final_url: str = ""


def is_url(line: str) -> bool:
    return bool(URL_RE.match(line))


def parse_playlist(path: Path) -> Playlist:
    """Parse common extended M3U playlists while preserving channel metadata."""
    header = "#EXTM3U"
    global_lines: list[str] = []
    entries: list[PlaylistEntry] = []
    prefix_lines: list[str] = []
    current_lines: list[str] = []
    seen_header = False

    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("#EXTM3U") and not seen_header:
            header = line
            seen_header = True
            continue

        if line.startswith("#EXTINF"):
            if current_lines:
                prefix_lines.extend(current_lines)
            current_lines = prefix_lines + [line]
            prefix_lines = []
            continue

        if is_url(line):
            entries.append(
                PlaylistEntry(
                    index=len(entries) + 1,
                    lines=current_lines[:],
                    url=line,
                )
            )
            current_lines = []
            continue

        if current_lines:
            current_lines.append(line)
        else:
            prefix_lines.append(line)

    if current_lines:
        prefix_lines.extend(current_lines)

    if prefix_lines:
        global_lines.extend(prefix_lines)

    return Playlist(header=header, global_lines=global_lines, entries=entries)


def extract_channel_options(entry: PlaylistEntry) -> dict[str, str]:
    options: dict[str, str] = {}

    for line in entry.lines:
        if line.startswith("#EXTINF"):
            for key, value in ATTRIBUTE_RE.findall(line):
                options.setdefault(key.lower(), value)
            continue

        if line.startswith("#EXTVLCOPT:"):
            key, separator, value = line[len("#EXTVLCOPT:") :].partition("=")
            if separator:
                options[key.strip().lower()] = value.strip()

    return options


def build_headers(entry: PlaylistEntry) -> dict[str, str]:
    options = extract_channel_options(entry)
    headers = {
        "User-Agent": options.get("http-user-agent", DEFAULT_USER_AGENT),
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.8",
        "Connection": "keep-alive",
    }

    referer = options.get("http-referrer") or options.get("http-referer")
    if referer:
        headers["Referer"] = referer

    origin = options.get("http-origin")
    if origin:
        headers["Origin"] = origin

    cookie = options.get("http-cookie")
    if cookie:
        headers["Cookie"] = cookie

    return headers


def get_session() -> requests.Session:
    session = getattr(THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=DEFAULT_WORKERS,
            pool_maxsize=DEFAULT_WORKERS,
            max_retries=0,
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        THREAD_LOCAL.session = session
    return session


def compact_reason(value: object, limit: int = 180) -> str:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def response_ok(status_code: int) -> bool:
    return 200 <= status_code < 400 or status_code == 206


def fetch(
    session: requests.Session,
    url: str,
    headers: dict[str, str],
    timeout: float,
    retries: int,
    stream: bool = True,
) -> requests.Response:
    last_error = "request failed"

    for attempt in range(retries + 1):
        try:
            response = session.get(
                url,
                headers=headers,
                timeout=(timeout, timeout),
                stream=stream,
                allow_redirects=True,
            )
        except requests.RequestException as exc:
            last_error = compact_reason(exc)
        else:
            if response.status_code in RETRY_STATUSES and attempt < retries:
                last_error = f"HTTP {response.status_code}"
                response.close()
            else:
                return response

        if attempt < retries:
            time.sleep(0.35 * (attempt + 1))

    raise requests.RequestException(last_error)


def read_limited_text(response: requests.Response) -> str:
    data = bytearray()
    for chunk in response.iter_content(chunk_size=8192):
        if not chunk:
            continue
        data.extend(chunk)
        if len(data) >= PLAYLIST_READ_LIMIT:
            break

    encoding = response.encoding or "utf-8"
    return bytes(data).decode(encoding, errors="replace")


def hls_uris(text: str, limit: int = HLS_URI_PROBE_LIMIT) -> list[str]:
    uris: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            uris.append(line)
            if len(uris) >= limit:
                break

    return uris


def looks_like_hls_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return path.endswith((".m3u8", ".m3u")) or ".m3u8" in path


def looks_like_mpd_url(url: str) -> bool:
    return urlparse(url).path.lower().endswith(".mpd")


def looks_like_html(content_type: str, sample: bytes) -> bool:
    stripped = sample.lstrip().lower()
    return (
        "text/html" in content_type.lower()
        or stripped.startswith(b"<!doctype html")
        or stripped.startswith(b"<html")
    )


def probe_bytes(
    entry: PlaylistEntry,
    session: requests.Session,
    url: str,
    headers: dict[str, str],
    timeout: float,
    retries: int,
    label: str = "stream",
) -> ProbeResult:
    probe_headers = dict(headers)
    probe_headers["Range"] = f"bytes=0-{PROBE_BYTES - 1}"

    with fetch(session, url, probe_headers, timeout, retries, stream=True) as response:
        status_code = response.status_code
        final_url = response.url

        if not response_ok(status_code):
            return ProbeResult(
                entry,
                live=False,
                reason=f"HTTP {status_code}",
                http_status=status_code,
                final_url=final_url,
            )

        content_type = response.headers.get("Content-Type", "")
        sample = b""
        for chunk in response.iter_content(chunk_size=PROBE_BYTES):
            if chunk:
                sample = chunk
                break

        if not sample:
            content_length = response.headers.get("Content-Length")
            if content_length and content_length != "0":
                return ProbeResult(
                    entry,
                    live=True,
                    reason=f"{label} reachable; non-empty Content-Length",
                    http_status=status_code,
                    final_url=final_url,
                )
            return ProbeResult(
                entry,
                live=False,
                reason=f"{label} returned no data",
                http_status=status_code,
                final_url=final_url,
            )

        if looks_like_html(content_type, sample):
            return ProbeResult(
                entry,
                live=False,
                reason="returned HTML instead of media",
                http_status=status_code,
                final_url=final_url,
            )

        return ProbeResult(
            entry,
            live=True,
            reason=f"{label} reachable; received {len(sample)} bytes",
            http_status=status_code,
            final_url=final_url,
        )


def probe_hls(
    entry: PlaylistEntry,
    session: requests.Session,
    url: str,
    headers: dict[str, str],
    timeout: float,
    retries: int,
    probe_segments: bool,
    depth: int = 0,
) -> ProbeResult:
    with fetch(session, url, headers, timeout, retries, stream=True) as response:
        status_code = response.status_code
        final_url = response.url

        if not response_ok(status_code):
            return ProbeResult(
                entry,
                live=False,
                reason=f"HTTP {status_code}",
                http_status=status_code,
                final_url=final_url,
            )

        text = read_limited_text(response)

    if "#EXTM3U" not in text[:2048]:
        return ProbeResult(
            entry,
            live=False,
            reason="HTTP OK but response is not an HLS playlist",
            http_status=status_code,
            final_url=final_url,
        )

    if not probe_segments:
        return ProbeResult(
            entry,
            live=True,
            reason="HLS playlist reachable",
            http_status=status_code,
            final_url=final_url,
        )

    uris = hls_uris(text)
    if not uris:
        return ProbeResult(
            entry,
            live=False,
            reason="HLS playlist has no playable URI",
            http_status=status_code,
            final_url=final_url,
        )

    is_master_playlist = "#EXT-X-STREAM-INF" in text
    last_result: Optional[ProbeResult] = None

    for uri in uris:
        next_url = urljoin(final_url, uri)
        if depth < 2 and (is_master_playlist or looks_like_hls_url(next_url)):
            result = probe_hls(
                entry,
                session,
                next_url,
                headers,
                timeout,
                retries,
                probe_segments,
                depth + 1,
            )
        else:
            result = probe_bytes(
                entry,
                session,
                next_url,
                headers,
                timeout,
                retries,
                label="HLS segment",
            )

        if result.live:
            return result

        last_result = result

    return ProbeResult(
        entry,
        live=False,
        reason=f"HLS URI probes failed: {last_result.reason if last_result else 'unknown'}",
        http_status=last_result.http_status if last_result else status_code,
        final_url=last_result.final_url if last_result else final_url,
    )


def probe_mpd(
    entry: PlaylistEntry,
    session: requests.Session,
    url: str,
    headers: dict[str, str],
    timeout: float,
    retries: int,
) -> ProbeResult:
    with fetch(session, url, headers, timeout, retries, stream=True) as response:
        status_code = response.status_code
        final_url = response.url

        if not response_ok(status_code):
            return ProbeResult(
                entry,
                live=False,
                reason=f"HTTP {status_code}",
                http_status=status_code,
                final_url=final_url,
            )

        text = read_limited_text(response)

    if "<mpd" not in text[:4096].lower():
        return ProbeResult(
            entry,
            live=False,
            reason="HTTP OK but response is not a DASH manifest",
            http_status=status_code,
            final_url=final_url,
        )

    return ProbeResult(
        entry,
        live=True,
        reason="DASH manifest reachable",
        http_status=status_code,
        final_url=final_url,
    )


def probe_entry(entry: PlaylistEntry, args: argparse.Namespace) -> ProbeResult:
    session = get_session()
    headers = build_headers(entry)
    probe_segments = not args.no_segment_probe

    try:
        if looks_like_hls_url(entry.url):
            return probe_hls(
                entry,
                session,
                entry.url,
                headers,
                args.timeout,
                args.retries,
                probe_segments,
            )

        if looks_like_mpd_url(entry.url):
            return probe_mpd(
                entry,
                session,
                entry.url,
                headers,
                args.timeout,
                args.retries,
            )

        return probe_bytes(
            entry,
            session,
            entry.url,
            headers,
            args.timeout,
            args.retries,
        )
    except requests.RequestException as exc:
        return ProbeResult(entry, live=False, reason=compact_reason(exc))


def dedupe_by_url(entries: list[PlaylistEntry]) -> list[PlaylistEntry]:
    seen: set[str] = set()
    unique: list[PlaylistEntry] = []

    for entry in entries:
        key = entry.url.strip()
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)

    return unique


def run_checks(entries: list[PlaylistEntry], args: argparse.Namespace) -> list[ProbeResult]:
    results_by_index: dict[int, ProbeResult] = {}
    total = len(entries)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_entry = {
            executor.submit(probe_entry, entry, args): entry for entry in entries
        }

        for checked, future in enumerate(
            concurrent.futures.as_completed(future_to_entry), start=1
        ):
            entry = future_to_entry[future]
            try:
                result = future.result()
            except Exception as exc:  # Keep one bad probe from killing the full run.
                result = ProbeResult(entry, live=False, reason=compact_reason(exc))

            results_by_index[entry.index] = result

            if checked % args.progress_every == 0 or checked == total:
                live_count = sum(1 for item in results_by_index.values() if item.live)
                print(f"Checked {checked}/{total} ({live_count} live so far)...")

    return [results_by_index[entry.index] for entry in entries]


def write_playlist(
    path: Path,
    playlist: Playlist,
    entries: list[PlaylistEntry],
    dead_reasons: Optional[dict[int, str]] = None,
) -> None:
    output_lines = [playlist.header]

    if playlist.global_lines:
        output_lines.append("")
        output_lines.extend(playlist.global_lines)

    if entries:
        output_lines.append("")

    for entry in entries:
        if dead_reasons and entry.index in dead_reasons:
            output_lines.append(f"; DEAD: {dead_reasons[entry.index]}")

        output_lines.extend(entry.lines)
        output_lines.append(entry.url)
        output_lines.append("")

    path.write_text("\n".join(output_lines).rstrip() + "\n", encoding="utf-8")


def write_report(path: Path, results: list[ProbeResult]) -> None:
    with path.open("w", encoding="utf-8", newline="") as report_file:
        writer = csv.DictWriter(
            report_file,
            fieldnames=[
                "status",
                "index",
                "name",
                "url",
                "reason",
                "http_status",
                "final_url",
            ],
        )
        writer.writeheader()

        for result in results:
            writer.writerow(
                {
                    "status": "live" if result.live else "dead",
                    "index": result.entry.index,
                    "name": result.entry.name,
                    "url": result.entry.url,
                    "reason": result.reason,
                    "http_status": result.http_status or "",
                    "final_url": result.final_url,
                }
            )


def ensure_safe_outputs(input_path: Path, output_paths: list[Optional[Path]]) -> None:
    input_resolved = input_path.resolve()
    seen_outputs: dict[Path, str] = {}

    for output_path in output_paths:
        if output_path is None:
            continue

        resolved = output_path.resolve()
        if resolved == input_resolved:
            raise SystemExit(f"Refusing to overwrite input file: {output_path}")

        if resolved in seen_outputs:
            raise SystemExit(
                f"Output paths must be unique: {seen_outputs[resolved]} and {output_path}"
            )

        seen_outputs[resolved] = str(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check an M3U playlist and keep only live IPTV streams."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=DEFAULT_INPUT,
        help=f"Input M3U playlist. Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Live-only playlist output. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--dead-output",
        default=DEFAULT_DEAD_OUTPUT,
        help=f"Dead-link playlist output. Default: {DEFAULT_DEAD_OUTPUT}",
    )
    parser.add_argument(
        "--report",
        default=DEFAULT_REPORT,
        help=f"CSV report output. Default: {DEFAULT_REPORT}",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"Connect/read timeout in seconds. Default: {DEFAULT_TIMEOUT}",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Concurrent link checks. Default: {DEFAULT_WORKERS}",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help=f"Retries for transient network errors. Default: {DEFAULT_RETRIES}",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="Print progress after this many completed checks. Default: 25",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Only check the first N parsed streams. Useful for quick test runs.",
    )
    parser.add_argument(
        "--dedupe-url",
        action="store_true",
        help="Skip exact duplicate stream URLs before checking.",
    )
    parser.add_argument(
        "--no-segment-probe",
        action="store_true",
        help="For HLS links, only verify the playlist URL instead of a media segment.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    dead_output_path = Path(args.dead_output) if args.dead_output else None
    report_path = Path(args.report) if args.report else None

    if not input_path.exists():
        print(f"Error: could not find input playlist: {input_path}", file=sys.stderr)
        return 1

    ensure_safe_outputs(input_path, [output_path, dead_output_path, report_path])

    print(f"Reading {input_path}...")
    playlist = parse_playlist(input_path)
    entries = playlist.entries

    if args.dedupe_url:
        before = len(entries)
        entries = dedupe_by_url(entries)
        print(f"Removed {before - len(entries)} exact duplicate URLs before checking.")

    if args.limit is not None:
        entries = entries[: args.limit]
        print(f"Limit enabled: checking the first {len(entries)} streams only.")

    if not entries:
        print("No stream entries found.")
        return 1

    print(f"Found {len(entries)} streams. Testing links...")
    started_at = time.time()
    results = run_checks(entries, args)

    live_results = [result for result in results if result.live]
    dead_results = [result for result in results if not result.live]
    live_entries = [result.entry for result in live_results]
    dead_entries = [result.entry for result in dead_results]
    dead_reasons = {result.entry.index: result.reason for result in dead_results}

    print(f"Writing {len(live_entries)} live streams to {output_path}...")
    write_playlist(output_path, playlist, live_entries)

    if dead_output_path:
        print(f"Writing {len(dead_entries)} dead streams to {dead_output_path}...")
        write_playlist(dead_output_path, playlist, dead_entries, dead_reasons)

    if report_path:
        print(f"Writing check report to {report_path}...")
        write_report(report_path, results)

    elapsed = round(time.time() - started_at, 2)
    print(
        f"Done in {elapsed}s. Live: {len(live_entries)}. "
        f"Dead: {len(dead_entries)}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
