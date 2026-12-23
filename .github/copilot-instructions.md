# Copilot Instructions — DeepKLOX

Read [`AGENTS.md`](../AGENTS.md) first; it holds this repository's guidance.

## PR review: license header check (mandatory)

When reviewing a pull request, check every newly added source file (`.c`,
`.h`, `.cc`, `.cpp`, `.cxx`, `.hpp`, `.hxx`, `.inl`, `.ipp`, `.cu`, `.cuh`,
`.py`, `.pyi`, `.sh`, `.cmake`, `CMakeLists.txt`; ignore `third-party/` and
empty files) for both of the following lines in its top comment header:

- `Copyright (C) <year> Intel Corporation, All rights reserved.`
- `SPDX-License-Identifier: BSD-3-Clause`

If any newly added source file is missing either the Intel copyright notice
or `SPDX-License-Identifier: BSD-3-Clause`, you **must** leave an explicit
review comment on that file asking the author to add the required Intel
BSD-3-Clause header (see [`CONTRIBUTING.md`](../CONTRIBUTING.md#license-header)).
Do not omit or silently skip missing license headers.
