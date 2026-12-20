# Unity Catalog Extension

DuckDB extension for reading and writing [Delta Lake](https://delta.io/) tables via the [Unity Catalog](https://www.unitycatalog.io/) API.

For full documentation, see [duckdb.org/docs/extensions/unity_catalog](https://duckdb.org/docs/extensions/unity_catalog).

## Quick Start

```sql
INSTALL unity_catalog;
INSTALL delta;
LOAD delta;
LOAD unity_catalog;

CREATE SECRET (
    TYPE unity_catalog,
    TOKEN '⟨token⟩',
    ENDPOINT '⟨endpoint⟩',
    AWS_REGION '⟨region⟩'
);
ATTACH 'my_catalog' AS my_catalog (TYPE unity_catalog);
SELECT * FROM my_catalog.my_schema.my_table;
```

## Delta Sharing (Open Sharing)

Tables whose `data_source_format` is `DELTASHARING` are read through the
[Delta Sharing protocol](https://github.com/delta-io/delta-sharing/blob/main/PROTOCOL.md) using a
`delta_sharing` secret:

```sql
CREATE SECRET ds (
    TYPE delta_sharing,
    ENDPOINT '⟨sharing endpoint⟩',
    TOKEN '⟨recipient bearer token⟩',  -- BEARER_TOKEN is accepted as an alias
    SHARE '⟨share name⟩'               -- optional; defaults to the Unity Catalog catalog name
);
```

The secret whose `SHARE` (or name) matches the Unity Catalog catalog name (not the `ATTACH` alias) is used.
A single secret is used even if its `SHARE` differs; with several and no match, the query fails.
Columns are matched to the parquet files by name. Time travel is not supported. Current limitations: parquet-format tables only; no
deletion vectors, partitioned tables or column mapping; no server-side predicate/limit pushdown.
Databricks-to-Databricks shares expose no Open Sharing endpoint and are not supported.

## Build Configuration

See `extension_config.cmake` to switch between a local delta checkout and the GitHub release.
