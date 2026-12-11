"""
Standalone diagnostic for PalmSensSource.

Run this directly (outside the GUI) to test whether the .pssession
import path works. Uses FILEPATH as the placeholder — replace it with
the full path to a .pssession file, or to a folder containing them.

    python -m DMU.DMUI.test_palmsens_import
    # or, if this file sits next to Data_Containers.py:
    python test_palmsens_import.py

What it checks, in order:
  1. PalmSensSource can be constructed and can_load() says True.
  2. peek_classified() returns (mid, title, None, None) tuples.
  3. load() returns a LoadedFile with the expected measurement count.
  4. Each Measurement has curves, columns, log, run_info, raw_info
     populated (the Keithley-parity fields the tree needs).
  5. print_measurement_summary() dumps what the plot code will see.
"""
from pathlib import Path
import traceback
import numpy as np

from DMU.DMUI.Data_Containers import PalmSensSource, DataSourceRegistry
from DMU.custom_logger import get_custom_logger
logger = get_custom_logger("DMUI_DataContainers_Test")

FILEPATH = Path(r"C:\Users\vidar\Box\Redox_Me_Postdoc\Devices\Electrode_V1\RME_Vxx\CV and CA Data\2026-06-03_RME-v4_04_CV_CA Data")
# If FILEPATH points to a folder, the script will scan it for .pssession
# files. If it points to a file, only that file is tested.


def _resolve_targets(target: Path) -> list[Path]:
    """Accept a file or a folder; return the list of .pssession paths."""
    target = Path(target).resolve()
    if target.is_file():
        if target.suffix.lower() != ".pssession":
            print(f"WARNING: {target} is not a .pssession file.")
        return [target]
    if target.is_dir():
        files = sorted(p for p in target.iterdir()
                       if p.is_file() and p.suffix.lower() == ".pssession")
        if not files:
            print(f"WARNING: no .pssession files in {target}")
        return files
    print(f"ERROR: {target} does not exist.")
    return []


def _print_separator(label: str) -> None:
    print()
    print("=" * 72)
    print(label)
    print("=" * 72)


def test_can_load(src: PalmSensSource, files: list[Path]) -> bool:
    _print_separator("STEP 1: can_load()")
    ok = True
    for f in files:
        result = src.can_load(f)
        print(f"  {f.name}: can_load -> {result}")
        if not result:
            ok = False
    return ok


def test_peek(src: PalmSensSource, files: list[Path]) -> bool:
    _print_separator("STEP 2: peek_classified()")
    ok = True
    for f in files:
        print(f"  {f.name}:")
        try:
            rows = src.peek_classified(f)
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            ok = False
            continue

        if not rows:
            print(f"    (empty — no measurements found)")
            ok = False
            continue

        for mid, title, dev, sub in rows:
            print(f"    mid={mid!r:>4}  title={title!r:40}  "
                  f"dev={dev!r}  sub={sub!r}")
            if not (isinstance(mid, int)
                    and isinstance(title, str)
                    and dev is None and sub is None):
                print(f"    WARNING: unexpected tuple shape in {rows[0]}")
    return ok


def test_load(src: PalmSensSource, files: list[Path]) -> dict[Path, object]:
    _print_separator("STEP 3: load()")
    loaded = {}
    for f in files:
        print(f"  {f.name}:")
        try:
            lf = src.load(f)
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            continue

        n = len(lf.measurements)
        print(f"    LoadedFile: {n} measurement(s), "
              f"source_type={lf.source_type!r}, "
              f"folder_store={lf.folder_store!r}")
        if n == 0:
            print(f"    WARNING: load() returned zero measurements.")
        loaded[f] = lf
    return loaded


def test_measurements(loaded: dict[Path, object]) -> bool:
    _print_separator("STEP 4: Measurement field population")
    ok = True
    for f, lf in loaded.items():
        for i, m in enumerate(lf.measurements):
            print(f"\n  {f.name} :: measurement[{i}]")
            print(f"    id:        {m.measurement_id!r}")
            print(f"    title:     {m.title!r}")
            print(f"    timestamp: {m.timestamp!r}")
            print(f"    comment:   {m.comment!r}")
            print(f"    curves:    {len(m.curves)}")
            print(f"    columns:   {list(m.columns.keys())}")
            print(f"    col_units: {m.column_units}")
            print(f"    segments:  {m.segments!r}")
            print(f"    log:       {m.log}")
            print(f"    run_info:  {m.run_info}")
            print(f"    raw_info:  keys={list(m.raw_info.keys())}")
            print(f"    metadata:  {m.metadata}")

            # Sanity: Keithley parity requires at least one curve.
            if not m.curves:
                print(f"    WARNING: measurement has no curves.")
                ok = False

            # Sanity: every curve's arrays must be non-empty 1-D float.
            for ci, c in enumerate(m.curves):
                if not isinstance(c.x, np.ndarray):
                    print(f"    WARNING: curve[{ci}].x is "
                          f"{type(c.x).__name__}, not ndarray")
                    ok = False
                elif c.x.ndim != 1 or c.x.size == 0:
                    print(f"    WARNING: curve[{ci}].x shape={c.x.shape}")
                    ok = False
                if c.x.size != c.y.size:
                    print(f"    WARNING: curve[{ci}] x.size={c.x.size} "
                          f"!= y.size={c.y.size}")
                    ok = False
    return ok


def test_loaded_file_methods(loaded: dict[Path, object]) -> None:
    """LoadedFile.save() is a no-op for PalmSens (no pkl_path)."""
    _print_separator("STEP 5: LoadedFile.save() (should be a no-op)")
    for f, lf in loaded.items():
        try:
            lf.save()
            print(f"  {f.name}: save() OK "
                  f"(pkl_path={lf.pkl_path!r}, no-op as expected)")
        except Exception as exc:
            print(f"  {f.name}: save() raised "
                  f"{type(exc).__name__}: {exc}")


def test_second_load_uses_cache(src: PalmSensSource,
                                 files: list[Path]) -> None:
    """If the cache works, second load should be fast."""
    _print_separator("STEP 6: cache check (second load)")
    import time
    for f in files:
        t0 = time.perf_counter()
        _ = src.load(f)
        dt = time.perf_counter() - t0
        print(f"  {f.name}: second load took {dt * 1000:.1f} ms")


def main() -> None:
    _print_separator("PalmSensSource diagnostic")
    print(f"Target: {FILEPATH}")
    print(f"Exists: {FILEPATH.exists()}")

    src = PalmSensSource()
    files = _resolve_targets(FILEPATH)
    if not files:
        print("\nNo .pssession files to test — aborting.")
        return

    print(f"\nTesting {len(files)} file(s).")

    ok_can = test_can_load(src, files)
    ok_peek = test_peek(src, files)
    loaded = test_load(src, files)
    ok_meas = test_measurements(loaded)
    test_loaded_file_methods(loaded)
    test_second_load_uses_cache(src, files)

    _print_separator("Summary")
    print(f"  can_load:        {'PASS' if ok_can else 'FAIL'}")
    print(f"  peek_classified: {'PASS' if ok_peek else 'FAIL'}")
    print(f"  load:            "
          f"{'PASS' if loaded else 'FAIL'}")
    print(f"  field population:{' PASS' if ok_meas else ' FAIL'}")

    if ok_can and ok_peek and loaded and ok_meas:
        print("\nSource layer looks healthy. If the GUI still shows nothing, "
              "the problem is downstream (tree population, tick handling, "
              "or _on_entry_selected) — not PalmSensSource.")
    else:
        print("\nSource layer has a problem. Look at the FAIL / WARNING / "
              "traceback lines above.")


if __name__ == "__main__":
    main()