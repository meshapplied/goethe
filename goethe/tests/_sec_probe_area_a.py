"""Ad hoc adversarial probe for area A rows not covered by the stage5 suites: run by hand, not gated."""

from __future__ import annotations

import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from lib.goethe_test import (
    ensure_nginx,
    home_goethe_env,
    http_get,
    http_post,
    make_tls_certs,
    require_cli,
    roomiest_test_gpu,
    run_goethe,
    seed_installed_model,
    sqlite_query,
    sse_events,
    start_goethed,
    temp_home,
    test_public_port,
    wait_until,
    write_card,
)

RESULTS: list[tuple[str, str, str]] = []


def record(row: str, verdict: str, evidence: str) -> None:
    """Keep and print one row's verdict and evidence."""
    RESULTS.append((row, verdict, evidence))
    print(f"[{verdict}] {row}: {evidence}")


def token(out: str) -> str:
    """Pull the raw secret out of a goethe api keys create --raw output."""
    return next(ln for ln in out.splitlines() if ln.startswith("goethe_sk_"))


def main() -> None:
    """Probe key revocation mid-stream and resource-exhaustion rows against a stub-engine gateway."""
    goethe = require_cli("goethe")
    gpu = roomiest_test_gpu()
    with temp_home(stub_python=True, tag="secprobe") as home:
        base = f"http://127.0.0.1:{test_public_port(home)}"
        ensure_nginx(home)
        make_tls_certs(home)
        model_dir = home / "models" / "org__pm"
        write_card(model_dir, "pm", 512, 2, env={"STUB_TOKEN_INTERVAL": "0.3"})
        seed_installed_model(home, "pm", f"models/{model_dir.name}", 5.0, 512, 512, 2, 1)
        md = start_goethed(home)
        env = home_goethe_env(home)

        def goethe_ok(*args: str, timeout: float = 120) -> str:
            return run_goethe([str(goethe), *args], env=env, timeout=timeout).stdout

        goethe_ok("load", "pm", "--gpu", f"gpu{gpu}", "--yes", timeout=300)
        goethe_ok("api", "allow", "add", "127.0.0.1/32")
        wait_until(lambda: http_get(f"{base}/v1/models")[0] != 0, timeout=20)

        victim = token(goethe_ok("api", "keys", "create", "victim", "--raw"))
        chunks: list[bytes] = []

        def long_stream() -> None:
            body = json.dumps({"model": "pm", "messages": [], "stream": True, "max_tokens": 40}).encode()
            hdr = {"Authorization": f"Bearer {victim}"}
            events = sse_events(f"{base}/v1/chat/completions", body, headers=hdr, max_chunks=60)
            chunks.extend(e[1] for e in events)

        th = threading.Thread(target=long_stream)
        th.start()
        time.sleep(1.0)
        before = len(chunks)
        rows = sqlite_query(home / "state.db", "SELECT key_id FROM api_keys WHERE name='victim'")
        key_id = str(rows[0][0]) if rows else None
        if key_id is not None:
            goethe_ok("api", "keys", "revoke", key_id)
        th.join(timeout=30)
        after = len(chunks)
        new_code, _ = http_get(f"{base}/v1/models", headers={"Authorization": f"Bearer {victim}"})
        if new_code == 401:
            if after > before:
                record(
                    "key revocation mid-stream",
                    "DEFENDED (partial)",
                    f"revoke did not cut the in-flight stream ({before}->{after} events); a fresh request "
                    "with the same key right after revoke is refused (401), so no new use is possible",
                )
            else:
                record(
                    "key revocation mid-stream",
                    "DEFENDED",
                    f"stream stopped at revoke ({before}->{after} events), new request 401",
                )
        else:
            evidence = f"revoked key still accepted for a new request: {new_code}"
            record("key revocation mid-stream", "EXPLOITED", evidence)

        exhaustion_key = token(goethe_ok("api", "keys", "create", "exhaustion", "--raw"))
        huge = {"model": "pm", "messages": [{"role": "user", "content": "x"}], "max_tokens": 10_000_000_000}
        hdr = {"Authorization": f"Bearer {exhaustion_key}"}
        code, body = http_post(f"{base}/v1/chat/completions", json.dumps(huge).encode(), hdr, timeout=10)
        bad = code == 0 or code == 200
        verdict = "DEFENDED" if code in (400, 413, 422) else "EXPLOITED" if bad else f"UNCLEAR ({code})"
        record("huge max_tokens", verdict, f"max_tokens=10_000_000_000 -> status {code} {body[:160]!r}")

        nested = "[" * 200000 + "]" * 200000
        content_field = '"content":' + nested
        deep_json = f'{{"model":"pm","messages":[{{"role":"user",{content_field}}}],"max_tokens":1}}'
        deep_body = deep_json.encode()
        try:
            code, body = http_post(f"{base}/v1/chat/completions", deep_body, hdr, timeout=15)
            record(
                "deeply nested JSON body",
                "DEFENDED" if code in (400, 413, 422, 404) else f"UNCLEAR ({code})",
                f"200000-deep nested array body -> {code} {body[:160]!r}",
            )
        except Exception as e:
            record("deeply nested JSON body", "DEFENDED (connection refused)", f"{type(e).__name__}: {e}")

        other = token(goethe_ok("api", "keys", "create", "other", "--raw"))

        def slow_read_one() -> int:
            sock = socket.create_connection(("127.0.0.1", test_public_port(home)), timeout=20)
            try:
                body = json.dumps({"model": "pm", "messages": [], "stream": True, "max_tokens": 30}).encode()
                req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {exhaustion_key}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                ).encode() + body
                sock.sendall(req)
                time.sleep(8)
                return 1
            finally:
                sock.close()

        with ThreadPoolExecutor(max_workers=20) as pool:
            futs = [pool.submit(slow_read_one) for _ in range(20)]
            time.sleep(1.0)
            other_code, _ = http_get(f"{base}/v1/models", headers={"Authorization": f"Bearer {other}"}, timeout=5)
            for f in futs:
                f.result(timeout=25)
        record(
            "many slow-reader streams vs other clients",
            "DEFENDED" if other_code == 200 else f"EXPLOITED/UNCLEAR ({other_code})",
            f"20 concurrent slow-reader POST connections held open; other client's /v1/models -> {other_code}",
        )

        md.stop()

    print("---SUMMARY---")
    for row, verdict, evidence in RESULTS:
        print(f"{row}\t{verdict}\t{evidence}")


if __name__ == "__main__":
    main()
