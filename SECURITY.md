# Security policy

## Reporting a vulnerability

Do not open a public issue for a security problem.

Report it privately through GitHub: open the repository's **Security** tab
and choose **Report a vulnerability**. Include:

- what the problem is and what an attacker could do with it;
- the steps or the input that reproduce it;
- the version or commit you tested.

We will confirm that we received the report. Once the problem is
confirmed, we agree on a fix and a disclosure date with you.

## Supported versions

Inkwell has no stable release yet. Only the `main` branch receives fixes.

## Scope

Areas where a report is most useful:

- **GGUF parsing.** Model files come from third parties. A malformed file
  must produce an error, never memory corruption or an out-of-bounds read.
- **The HTTP server** (`inkwell-server`). It has no authentication and
  listens on `127.0.0.1` by default. Setting `INKWELL_SERVER_HOST` to a
  public address exposes it to that network: this is expected behavior,
  not a vulnerability.
- **`unsafe` code** in `inkwell-backend-metal`, `inkwell-backend-cuda`,
  `inkwell-bytes` and `inkwell-telemetry`.
