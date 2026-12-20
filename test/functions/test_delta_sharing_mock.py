"""Offline end-to-end test of the Delta Sharing (DELTASHARING) read path.

Mocks both a Unity Catalog server (returning data_source_format='DELTASHARING') and an Open
Sharing Delta Sharing server (POST .../shares/{share}/schemas/{schema}/tables/{table}/query
returning NDJSON with presigned parquet URLs) on a local HTTP server.
"""

import http.server
import json
import subprocess
import threading
from pathlib import Path

import pytest

from uc import build_dir, load_statements

CATALOG = "ds_cat"
SHARE = "my_share"
SCHEMA = "ds_sch"
TABLE = "shared_days"
DS_TOKEN = "ds-recipient-token-123"
DAYS = ("Mon", "Tue", "Wed")
ROWS_PER_FILE = 10


def _duckdb_bin():
    binary = build_dir() / "duckdb"
    if not binary.exists():
        pytest.skip(f"duckdb CLI not built at {binary} (set BUILD_DIR)")
    return str(binary)


def _run_sql(sql, timeout=60):
    return subprocess.run(
        [_duckdb_bin(), "-unsigned", "-noheader", "-list", "-c", sql],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def scalar(result):
    lines = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
    assert lines, f"no output\n--- stderr ---\n{result.stderr}"
    return lines[-1]


@pytest.fixture(scope="module")
def parquet_bytes_map(tmp_path_factory):
    d = tmp_path_factory.mktemp("ds_parquet_files")
    files = {}
    for i, day in enumerate(DAYS):
        path = d / f"{day}.parquet"
        lo = i * ROWS_PER_FILE + 1
        hi = lo + ROWS_PER_FILE
        r = _run_sql(f"COPY (SELECT id, '{day}' AS day FROM range({lo}, {hi}) t(id)) TO '{path}' (FORMAT parquet);")
        assert r.returncode == 0, r.stderr
        files[f"{day}.parquet"] = path.read_bytes()
    return files


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send_bytes(self, code, data, content_type="application/octet-stream", extra_headers=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _serve_presigned(self, name):
        data = self.server.parquet_files.get(name)
        if data is None:
            self._send_bytes(404, b"not found")
            return
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start_s, end_s = rng[len("bytes=") :].split("-", 1)
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else len(data) - 1
            end = min(end, len(data) - 1)
            slice_data = data[start : end + 1]
            self._send_bytes(
                206,
                slice_data,
                extra_headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{len(data)}",
                },
            )
            return
        self._send_bytes(200, data, extra_headers={"Accept-Ranges": "bytes"})

    def do_HEAD(self):
        if self.path.startswith("/presigned/"):
            name = self.path.split("/presigned/", 1)[1].split("?")[0]
            self._serve_presigned(name)
            return
        self._send_bytes(404, b"")

    def do_GET(self):
        if self.path.startswith("/presigned/"):
            name = self.path.split("/presigned/", 1)[1].split("?")[0]
            self._serve_presigned(name)
            return

        if "/api/2.1/unity-catalog/catalogs" in self.path:
            payload = {"catalogs": [{"name": CATALOG}]}
        elif "/api/2.1/unity-catalog/schemas" in self.path:
            payload = {"schemas": [{"name": SCHEMA, "catalog_name": CATALOG}]}
        elif "/api/2.1/unity-catalog/tables" in self.path:
            table_info = {
                "name": TABLE,
                "catalog_name": CATALOG,
                "schema_name": SCHEMA,
                "table_type": "MANAGED",
                "data_source_format": "DELTASHARING",
                "table_id": "ds-table-id-1",
                "columns": [
                    {"name": "id", "type_text": "long", "position": 0},
                    {"name": "day", "type_text": "string", "position": 1},
                ],
            }
            payload = {"tables": [table_info] if f"schema_name={SCHEMA}" in self.path else []}
        else:
            self._send_bytes(404, b'{"error_code":"NOT_FOUND","message":"unknown route"}', "application/json")
            return

        self._send_bytes(200, json.dumps(payload).encode(), "application/json")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode() if length else ""
        self.server.requests.append(
            {"method": "POST", "path": self.path, "auth": self.headers.get("Authorization", ""), "body": body}
        )

        expected_path = f"/ds/shares/{SHARE}/schemas/{SCHEMA}/tables/{TABLE}/query"
        if self.path != expected_path:
            self._send_bytes(404, f"unexpected path {self.path}".encode())
            return

        if self.headers.get("Authorization") != f"Bearer {DS_TOKEN}":
            self._send_bytes(401, b"unauthorized")
            return

        ndjson = self.server.ndjson_script(self.server.base_url)
        self._send_bytes(200, ndjson.encode(), "application/x-ndjson")


@pytest.fixture
def mock_ds_server(parquet_bytes_map):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    server.base_url = f"http://127.0.0.1:{port}"
    server.parquet_files = parquet_bytes_map
    server.requests = []
    server.ndjson_script = lambda base: "\n".join(
        [
            json.dumps({"protocol": {"minReaderVersion": 1}}),
            json.dumps({"metaData": {"id": "tbl-1", "format": {"provider": "parquet"}}}),
        ]
        + [
            json.dumps({"file": {"url": f"{base}/presigned/{day}.parquet?sig=abc", "id": day, "size": 100}})
            for day in DAYS
        ]
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _setup_sql(base_url, with_ds_secret=True, ds_secrets=None):
    """`ds_secrets`, if given, is a list of full CREATE SECRET statements that replaces the default one."""
    stmts = [
        load_statements(build_dir()),
        "LOAD httpfs;",
        f"CREATE SECRET uc_s (TYPE unity_catalog, TOKEN 'uc-tok', ENDPOINT '{base_url}');",
    ]
    if ds_secrets is not None:
        stmts.extend(ds_secrets)
    elif with_ds_secret:
        stmts.append(
            f"CREATE SECRET ds_s (TYPE delta_sharing, ENDPOINT '{base_url}/ds', TOKEN '{DS_TOKEN}', SHARE '{SHARE}');"
        )
    stmts.append(f"ATTACH '{CATALOG}' AS {CATALOG} (TYPE unity_catalog, SECRET uc_s, DEFAULT_SCHEMA '{SCHEMA}');")
    return "\n".join(stmts)


def test_delta_sharing_scan_success(mock_ds_server):
    sql = _setup_sql(mock_ds_server.base_url) + f"\nSELECT COUNT(*), SUM(id) FROM {CATALOG}.{SCHEMA}.{TABLE};"
    r = _run_sql(sql)
    assert r.returncode == 0, r.stderr
    assert scalar(r) == "30|465", f"got stdout={r.stdout!r} stderr={r.stderr!r}"
    assert len(mock_ds_server.requests) == 1
    assert mock_ds_server.requests[0]["auth"] == f"Bearer {DS_TOKEN}"


def test_delta_sharing_empty_table(mock_ds_server):
    mock_ds_server.ndjson_script = lambda base: "\n".join(
        [
            json.dumps({"protocol": {"minReaderVersion": 1}}),
            json.dumps({"metaData": {"id": "tbl-1", "format": {"provider": "parquet"}}}),
        ]
    )
    sql = _setup_sql(mock_ds_server.base_url) + f"\nSELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.{TABLE};"
    r = _run_sql(sql)
    assert r.returncode == 0, r.stderr
    assert scalar(r) == "0"


def test_delta_sharing_missing_secret_errors(mock_ds_server):
    sql = _setup_sql(mock_ds_server.base_url, with_ds_secret=False) + f"\nSELECT * FROM {CATALOG}.{SCHEMA}.{TABLE};"
    r = _run_sql(sql)
    assert r.returncode != 0
    assert "DELTASHARING" in r.stderr
    assert "delta_sharing" in r.stderr


def test_delta_sharing_deletion_vector_rejected(mock_ds_server):
    mock_ds_server.ndjson_script = lambda base: "\n".join(
        [
            json.dumps({"protocol": {"minReaderVersion": 3}}),
            json.dumps({"metaData": {"id": "tbl-1", "format": {"provider": "parquet"}}}),
            json.dumps(
                {
                    "file": {
                        "url": f"{base}/presigned/Mon.parquet",
                        "id": "Mon",
                        "deletionVector": {"storageType": "u", "pathOrInlineDv": "abc"},
                    }
                }
            ),
        ]
    )
    sql = _setup_sql(mock_ds_server.base_url) + f"\nSELECT * FROM {CATALOG}.{SCHEMA}.{TABLE};"
    r = _run_sql(sql)
    assert r.returncode != 0
    assert "deletion vectors" in r.stderr


def test_delta_sharing_non_parquet_provider_rejected(mock_ds_server):
    mock_ds_server.ndjson_script = lambda base: "\n".join(
        [
            json.dumps({"protocol": {"minReaderVersion": 1}}),
            json.dumps({"metaData": {"id": "tbl-1", "format": {"provider": "avro"}}}),
        ]
    )
    sql = _setup_sql(mock_ds_server.base_url) + f"\nSELECT * FROM {CATALOG}.{SCHEMA}.{TABLE};"
    r = _run_sql(sql)
    assert r.returncode != 0
    assert "unsupported format provider 'avro'" in r.stderr


def _ndjson(meta_extra=None):
    def script(base):
        meta = {"id": "tbl-1", "format": {"provider": "parquet"}}
        meta.update(meta_extra or {})
        return "\n".join(
            [
                json.dumps({"protocol": {"minReaderVersion": 1}}),
                json.dumps({"metaData": meta}),
                json.dumps({"file": {"url": f"{base}/presigned/Mon.parquet?sig=abc", "id": "Mon", "size": 100}}),
            ]
        )

    return script


def test_delta_sharing_partitioned_table_rejected(mock_ds_server):
    mock_ds_server.ndjson_script = _ndjson({"partitionColumns": ["day"]})
    r = _run_sql(_setup_sql(mock_ds_server.base_url) + f"\nSELECT * FROM {CATALOG}.{SCHEMA}.{TABLE};")
    assert r.returncode != 0
    assert "partitioned" in r.stderr


def test_delta_sharing_column_mapping_rejected(mock_ds_server):
    mock_ds_server.ndjson_script = _ndjson({"configuration": {"delta.columnMapping.mode": "name"}})
    r = _run_sql(_setup_sql(mock_ds_server.base_url) + f"\nSELECT * FROM {CATALOG}.{SCHEMA}.{TABLE};")
    assert r.returncode != 0
    assert "column mapping" in r.stderr


def test_delta_sharing_unauthorized_surfaces_http_error(mock_ds_server):
    secret = f"CREATE SECRET ds_bad (TYPE delta_sharing, ENDPOINT '{mock_ds_server.base_url}/ds', TOKEN 'wrong');"
    sql = _setup_sql(mock_ds_server.base_url, ds_secrets=[secret]) + f"\nSELECT * FROM {CATALOG}.{SCHEMA}.{TABLE};"
    r = _run_sql(sql)
    assert r.returncode != 0
    assert "401" in r.stderr


def test_delta_sharing_multiple_secrets_selected_by_share(mock_ds_server):
    base = mock_ds_server.base_url
    secrets = [
        f"CREATE SECRET ds_other (TYPE delta_sharing, ENDPOINT '{base}/other', TOKEN 'other-token', SHARE 'other');",
        f"CREATE SECRET ds_right (TYPE delta_sharing, ENDPOINT '{base}/ds', TOKEN '{DS_TOKEN}', SHARE '{CATALOG}');",
    ]
    sql = _setup_sql(base, ds_secrets=secrets) + f"\nSELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.{TABLE};"
    r = _run_sql(sql)
    assert r.returncode == 0, r.stderr
    assert scalar(r) == "30"
    assert mock_ds_server.requests[0]["auth"] == f"Bearer {DS_TOKEN}"


def test_delta_sharing_multiple_secrets_ambiguous_errors(mock_ds_server):
    base = mock_ds_server.base_url
    secrets = [
        f"CREATE SECRET ds_a (TYPE delta_sharing, ENDPOINT '{base}/a', TOKEN 'a', SHARE 'share_a');",
        f"CREATE SECRET ds_b (TYPE delta_sharing, ENDPOINT '{base}/b', TOKEN 'b', SHARE 'share_b');",
    ]
    sql = _setup_sql(base, ds_secrets=secrets) + f"\nSELECT * FROM {CATALOG}.{SCHEMA}.{TABLE};"
    r = _run_sql(sql)
    assert r.returncode != 0
    assert "none matches" in r.stderr
    assert mock_ds_server.requests == [], "must not send any token when the secret is ambiguous"


def test_delta_sharing_self_join_issues_one_query_request(mock_ds_server):
    sql = (
        _setup_sql(mock_ds_server.base_url)
        + f"\nSELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.{TABLE} a JOIN {CATALOG}.{SCHEMA}.{TABLE} b USING (id);"
    )
    r = _run_sql(sql)
    assert r.returncode == 0, r.stderr
    assert scalar(r) == "30"
    assert len(mock_ds_server.requests) == 1, "both scans in one statement must share one /query snapshot"


def test_delta_sharing_new_statement_refetches_files(mock_ds_server):
    q = f"SELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.{TABLE};"
    r = _run_sql(_setup_sql(mock_ds_server.base_url) + f"\n{q}\n{q}")
    assert r.returncode == 0, r.stderr
    assert len(mock_ds_server.requests) == 2, "the cache must not outlive the transaction (URLs expire)"


def test_delta_sharing_error_does_not_leak_presigned_signature(mock_ds_server):
    mock_ds_server.ndjson_script = lambda base: "\n".join(
        [
            json.dumps({"protocol": {"minReaderVersion": 1}}),
            json.dumps({"metaData": {"id": "tbl-1", "format": {"provider": "parquet"}}}),
            json.dumps({"file": {"url": f"{base}/presigned/Missing.parquet?sig=TOPSECRET123", "id": "x"}}),
        ]
    )
    r = _run_sql(_setup_sql(mock_ds_server.base_url) + f"\nSELECT * FROM {CATALOG}.{SCHEMA}.{TABLE};")
    assert r.returncode != 0
    assert "TOPSECRET123" not in r.stderr and "TOPSECRET123" not in r.stdout


def _write_parquet(tmp_path, name, select):
    path = tmp_path / name
    r = _run_sql(f"COPY ({select}) TO '{path}' (FORMAT parquet);")
    assert r.returncode == 0, r.stderr
    return path.read_bytes()


def test_delta_sharing_columns_are_matched_by_name(mock_ds_server, tmp_path):
    # First file lacks `day`; the second has the columns reordered, a narrower `id` type and an extra column
    mock_ds_server.parquet_files = {
        "Mon.parquet": _write_parquet(tmp_path, "a.parquet", "SELECT 1::BIGINT AS id"),
        "Tue.parquet": _write_parquet(tmp_path, "b.parquet", "SELECT 'Tue' AS day, 9 AS extra, 2::INTEGER AS id"),
        "Wed.parquet": _write_parquet(tmp_path, "c.parquet", "SELECT 'Wed' AS day, 3::BIGINT AS id"),
    }
    table = f"{CATALOG}.{SCHEMA}.{TABLE}"
    for query, expected in [
        (f"SELECT string_agg(id || ':' || coalesce(day, '-'), ',' ORDER BY id) FROM {table};", "1:-,2:Tue,3:Wed"),
        (f"SELECT day FROM {table} WHERE id = 2;", "Tue"),
        (f"SELECT id FROM {table} WHERE day = 'Wed';", "3"),
    ]:
        r = _run_sql(_setup_sql(mock_ds_server.base_url) + "\n" + query)
        assert r.returncode == 0, r.stderr
        assert scalar(r) == expected


def test_delta_sharing_time_travel_rejected(mock_ds_server):
    sql = _setup_sql(mock_ds_server.base_url) + f"\nSELECT * FROM {CATALOG}.{SCHEMA}.{TABLE} AT (VERSION => 1);"
    r = _run_sql(sql)
    assert r.returncode != 0
    assert "Time travel" in r.stderr, r.stderr
    assert mock_ds_server.requests == []


def test_delta_sharing_file_without_url_rejected(mock_ds_server):
    mock_ds_server.ndjson_script = lambda base: json.dumps({"file": {"id": "x"}})
    r = _run_sql(_setup_sql(mock_ds_server.base_url) + f"\nSELECT * FROM {CATALOG}.{SCHEMA}.{TABLE};")
    assert r.returncode != 0
    assert "has no url" in r.stderr, r.stderr


@pytest.mark.parametrize("options", ["TOKEN 't'", "ENDPOINT 'http://localhost'"])
def test_delta_sharing_incomplete_secret_rejected(mock_ds_server, options):
    secrets = [f"CREATE SECRET ds_bad (TYPE delta_sharing, {options});"]
    r = _run_sql(_setup_sql(mock_ds_server.base_url, ds_secrets=secrets))
    assert r.returncode != 0
    assert "requires a non-empty" in r.stderr, r.stderr
