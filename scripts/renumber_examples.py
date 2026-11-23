#!/usr/bin/env python3
"""Renumber `examples/src/NN_name.rs` to match the `[[example]]` order in Cargo.toml.

The manifest is the source of truth: its entries are already in reading order, so position N gets
prefix `NN`. Files are moved with `git mv` so history follows the rename. Cargo.toml paths and the
README example table are updated in the same run; regenerate `llms*.txt` afterwards.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "examples" / "Cargo.toml"
README = ROOT / "README.md"

ENTRY = re.compile(r'\[\[example\]\]\nname = "([^"]+)"\npath = "src/(\d{2})_([^"]+)\.rs"')


def main() -> None:
    manifest = MANIFEST.read_text()
    entries = [(name, number, stem) for name, number, stem in ENTRY.findall(manifest)]
    if not entries:
        raise SystemExit("no [[example]] entries found")

    renames: list[tuple[str, str, str, str]] = []
    for position, (name, old_number, stem) in enumerate(entries, start=1):
        new_number = f"{position:02d}"
        if new_number != old_number:
            renames.append((name, old_number, new_number, stem))

    # Ascending order: each target prefix was vacated by the previous move.
    for name, old_number, new_number, stem in sorted(renames, key=lambda item: int(item[1])):
        source = f"examples/src/{old_number}_{stem}.rs"
        target = f"examples/src/{new_number}_{stem}.rs"
        print(f"{name}: {source} -> {target}")
        subprocess.run(["git", "mv", source, target], cwd=ROOT, check=True)

    for _, old_number, new_number, stem in renames:
        manifest = manifest.replace(
            f'path = "src/{old_number}_{stem}.rs"',
            f'path = "src/{new_number}_{stem}.rs"',
        )
    MANIFEST.write_text(manifest)

    readme = README.read_text()
    for position, (name, _, _) in enumerate(entries, start=1):
        number = f"{position:02d}"
        readme = re.sub(
            rf"\| \d{{2}} \| `{re.escape(name)}` \|",
            f"| {number} | `{name}` |",
            readme,
        )
    README.write_text(readme)


if __name__ == "__main__":
    main()
