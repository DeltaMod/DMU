"""
Data containers and file-loading logic for DMUI.
"""
from dataclasses import dataclass, field
from typing import Protocol, Optional, Any
import json
import shutil
import numpy as np
import re
from pathlib import Path
import copy 
import pypalmsens as ps
    
try:
    from .Plotting_Tools import *
    from ..data_import_tools import (
        Keithley_xls_read_file, build_device_data, save_device_data,
        find_log_file, find_gui_log_file, gui_log_path, _log_fingerprint)
    from ..custom_logger import get_custom_logger
except ImportError:
    from DMU.DMUI.Plotting_Tools import *
    from DMU.data_import_tools import (
        Keithley_xls_read_file, build_device_data, save_device_data,
        find_log_file, find_gui_log_file, gui_log_path, _log_fingerprint)
    from DMU.custom_logger import get_custom_logger

logger = get_custom_logger("DMUI_DataContainers")

"""
################################################################### 
### DATA CLASSES FOR CONTAINING THE DATA OF EACH MEASUREMENT FILE #
###################################################################
""" 

@dataclass
class CurveData:
    """
    Each curve gets its own container class. 
    This way, we can more easily alter the contents and titles of each curve without modifying the base data.
    """
    name: str                      # display name, e.g. "Current [A]"
    x: np.ndarray
    y: np.ndarray
    x_unit: str = ""
    y_unit: str = ""
    source_key: str = ""           # for Keithley: the column name in the file
    segments: Optional[list[list[int]]] = None   # [[start, end], …] or None
    @property
    def unit_pair(self) -> tuple[str, str]:
        return (self.x_unit, self.y_unit)

@dataclass
class Measurement:
    """Many measurements will contain multiple curves, and therefore each measurement should be made up of curves that can all individually identify themselves."""
    measurement_id: int
    title: str
    timestamp: str = ""
    comment: str = ""
    curves: list[CurveData] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    # -- Logbook / Data Info ------------------------------------------
    # log: user-editable dict. Persisted to _LOGBOOK_GUI.json.
    log: dict = field(default_factory=dict)
    # run_info: read-only, curated fields the data source wants to
    # surface in the Data Info tab (Keithley: Test Name, Op Mode, …).
    run_info: dict = field(default_factory=dict)
    # raw_info: read-only, full dict from the source. Keithley: the
    # entire Settings dict. May be large; the GUI shows it collapsed.
    raw_info: dict = field(default_factory=dict)

    # Raw columns per measurement — populated for Keithley runs so that any
    # pair of columns can be plotted (V vs t, I vs t, V1 vs V2, …). The
    # pre-detected `curves` list stays as the "auto" view.
    columns: dict[str, np.ndarray] = field(default_factory=dict)
    column_units: dict[str, str] = field(default_factory=dict)

    # Segment boundaries for this run: [[start, end], …]. Empty if not a
    # dual-sweep / segmented measurement. Used by plot templates to slice
    # raw columns without needing per-curve segments.
    segments: list[list[int]] = field(default_factory=list)
    

@dataclass
class LoadedFile:
    path: Path
    source_type: str
    measurements: list[Measurement]
    group: Optional[str] = None
    subdevice: Optional[str] = None
    device_data: Optional[dict] = None       # reference into the folder store
    pkl_path: Optional[Path] = None
    folder_store: Optional["FolderStore"] = None

    def save(self):
        """
        Deprecated: prefer FolderStore.save_log(run_key, log).
        Kept for external callers that still edit device_data directly.
        Bypasses the store's LoadedFile-mirroring; do not mix with save_log().
        """
        if self.pkl_path is None or self.device_data is None:
            return
        import pickle
        with open(self.pkl_path, "wb") as f:
            pickle.dump(self.device_data, f)
            
# ---------------------------------------------------------------------------
# FolderStore — one per (folder, source); owns the pkl-backed device_data
# and the identity-stable LoadedFile cache. Plain class, not a @dataclass:
# see module notes.
# ---------------------------------------------------------------------------

_STORE_CACHE: dict[tuple[Path, str], "FolderStore"] = {}


def get_folder_store(folder: Path,
                     source_type: str,
                     build_measurement) -> "FolderStore":
    """
    Return (and lazily create) the singleton store for a folder.

    build_measurement: callable(i, run_key, run_data) -> Measurement.
                       Supplied by the DataSource so the store stays
                       source-agnostic.
    """
    key = (Path(folder).resolve(), source_type)
    if key not in _STORE_CACHE:
        _STORE_CACHE[key] = FolderStore(folder, source_type, build_measurement)
    return _STORE_CACHE[key]


def evict_folder_store(folder: Path) -> None:
    """Forget a folder's store (e.g. when the user removes it from the list)."""
    resolved = Path(folder).resolve()
    for key in [k for k in _STORE_CACHE if k[0] == resolved]:
        _STORE_CACHE.pop(key, None)


class FolderStore:
    """
    Owns one folder's pkl-backed `device_data` dict and every LoadedFile
    derived from it.

    Responsibilities:
      * lazy-load the pkl (or build it from raw XLS + LOG if missing)
      * hand out identity-stable LoadedFile instances per file
      * provide a cheap peek() (titles only, no curve extraction)
      * persist LOG edits back to the pkl and update live LoadedFiles
      * reload from disk when the user asks for a full re-sync

    Not thread-safe; the GUI is single-threaded.

    Not a @dataclass — see module notes:
      * `_data` / `_error` / `_loaded_files` are lazy-mutated internals
      * `pkl_path` is derived, not an input
      * identity is guaranteed by get_folder_store() (value semantics
        would be wrong: two callers must share the same device_data).
    """

    def __init__(self, folder: Path, source_type: str, build_measurement):
        self.folder: Path         = Path(folder).resolve()
        self.source_type: str     = source_type
        self.pkl_path: Path       = self.folder / f".dmui_{self.folder.name}.pkl"
        self._build_measurement   = build_measurement
        
        self._data: Optional[dict]                  = None
        self._loaded_files: dict[Path, LoadedFile]  = {}
        self._error: Optional[str] = None
        self.problems: list[dict] = [] 
        
    # -- lazy load ----------------------------------------------------------

    def _ensure(self) -> None:
        if self._data is not None:
            return
        self.problems.clear()

        # ── Build path — failure here means the folder is unusable. ──
        try:
            self._data = build_device_data(self.folder, problems=self.problems)
            self._error = None
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self.problems.append({
                "severity": "error",
                "category": "build",
                "folder":   str(self.folder.resolve()),
                "path":     str(self.folder),
                "run":      None,
                "message":  self._error,
                "line":     getattr(exc, "lineno", None),
                "column":   getattr(exc, "colno",  None),
            })
            raise

        # ── Diagnostic path — failure here is a bug in our checker, ──
        # ── not a problem with the folder. Never propagate.          ──
        try:
            self._check_folder_state()
        except Exception as exc:
            self.problems.append({
                "severity": "warning",
                "category": "diagnostic_error",
                "folder":   str(self.folder.resolve()),
                "path":     None,
                "run":      None,
                "message":  (f"Folder-state diagnostic check failed "
                             f"(this is a bug in the checker, not your "
                             f"data): {type(exc).__name__}: {exc}"),
                "line":     getattr(exc, "lineno", None),
                "column":   getattr(exc, "colno",  None),
            })
    def _check_folder_state(self) -> None:
        folder = self.folder
        log_path = find_gui_log_file(folder) or find_log_file(folder)
        xls_files = [f for f in folder.glob("*.xls")
                     if "LOG" not in f.stem.upper()]
        data = self._data or {}

        no_log_comment: list[str] = []
        no_device: list[str] = []
        no_subdevice: list[str] = []
        total = 0

        for _fname, run_key, run_data in self._iter_runs():
            total += 1
            log = run_data.get("LOG") or {}
            if log.get("Comment") == "NO LOG":
                no_log_comment.append(run_key)
            if not log.get("Device"):
                no_device.append(run_key)
            if not log.get("Subdevice"):
                no_subdevice.append(run_key)

        if total == 0:
            return

        existing = {p.get("category") for p in self.problems}

        def _add(sev, cat, msg):
            if cat in existing:
                return
            self.problems.append({
                "severity": sev,
                "category": cat,
                "folder": str(folder.resolve()),
                "path": str(log_path) if log_path else None,
                "run": None,
                "message": msg,
                "line": None,
                "column": None,
            })
            existing.add(cat)

        def _fmt(runs):
            ordered = sorted(runs)
            if len(ordered) <= 6:
                return ", ".join(ordered)
            return f"{', '.join(ordered[:6])}, … ({len(ordered)} total)"

        if log_path is None and xls_files:
            _add("warning", "missing_log",
                 f"No LOG file in folder ({len(xls_files)} data file(s)).")

        if no_log_comment:
            _add("warning", "no_log_entry",
                 f"{len(no_log_comment)}/{total} run(s) have Comment='NO LOG': "
                 f"{_fmt(no_log_comment)}")
        if no_device:
            _add("warning", "no_device",
                 f"{len(no_device)}/{total} run(s) have no Device.")
        if no_subdevice:
            _add("warning", "no_subdevice",
                 f"{len(no_subdevice)}/{total} run(s) have no Subdevice.")
    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def data(self) -> dict:
        """Read-only view. Use save_log()/reload() to change it."""
        self._ensure()
        return self._data

    # -- iteration ----------------------------------------------------------

    def _iter_runs(self):
        """Yield (filename, run_key, run_data).

        Files are sorted alphabetically; within each file, runs are
        sorted by the numeric portion of the run key. Two files sharing
        Run42 are distinct entries because filename is the outer key.
        """
        assert self._data is not None

        def _run_sort_key(run_key):
            s = str(run_key)
            m = re.search(r"(\d+)", s)
            if m:
                return (0, int(m.group(1)), s)
            return (1, 0, s)

        for fname in sorted(self._data.keys()):
            if fname == "_meta" or not isinstance(self._data[fname], dict):
                continue
            runs = self._data[fname]
            for run_key in sorted(runs.keys(), key=_run_sort_key):
                run_data = runs[run_key]
                if not isinstance(run_data, dict):
                    continue
                yield (fname, run_key, run_data)

    # -- public API ---------------------------------------------------------
    def peek(self, file_name: str) -> list[tuple[int, str]]:
        """Cheap listing: (measurement_id, title) for each run in a file."""
        try:
            self._ensure()
        except Exception:
            return []
        out: list[tuple[int, str]] = []
        i = 0
        for fname, run_key, run_data in self._iter_runs():
            if fname != file_name:
                continue
            title = (run_data.get("Settings") or {}).get("Test Name", "")
            out.append((i, f"{run_key}: {title}".strip(": ")))
            i += 1
        return out
    
    def peek_classified(self, file_name: str):  
        """Return [(id, title, device, subdevice), …] per run."""
        try:
            self._ensure()
        except Exception:
            return []
        out: list[tuple[int, str, Optional[str], Optional[str]]] = []
        i = 0
        for fname, run_key, run_data in self._iter_runs():
            if fname != file_name:
                continue
            title = (run_data.get("Settings") or {}).get("Test Name", "")
            log = run_data.get("LOG") or {}
            out.append((
                i,
                f"{run_key}: {title}".strip(": "),
                log.get("Device") or "Unlabelled",
                log.get("Subdevice") or "SD0",
            ))
            i += 1
        return out
    

    def load_file(self, path: Path) -> LoadedFile:
        path = Path(path).resolve()
        if path in self._loaded_files:
            return self._loaded_files[path]

        self._ensure()
        file_name = path.name
        measurements: list[Measurement] = []
        first_dev = first_sub = None
        i = 0

        for fname, run_key, run_data in self._iter_runs():
            if fname != file_name:
                continue
            if first_dev is None:
                log = run_data.get("LOG") or {}
                first_dev = log.get("Device")
                first_sub = log.get("Subdevice")
            measurements.append(self._build_measurement(i, run_key, run_data))
            i += 1

        lf = LoadedFile(
            path=path,
            source_type=self.source_type,
            measurements=measurements,
            device_data=self._data,
            pkl_path=self.pkl_path,
            group=first_dev,
            subdevice=first_sub,
            folder_store=self,
        )
        self._loaded_files[path] = lf
        return lf

    def save_log(self, filename: str, run_key: str, log: dict) -> bool:
        """Persist a GUI edit to _LOGBOOK_GUI.json (canonical form).

        Writes filename -> run -> info. The in-memory pkl node is
        updated, the fingerprint refreshed, and every live LoadedFile
        mirror updated so callers holding a Measurement reference see
        the change immediately.
        """
        self._ensure()

        node = None
        for fname, rk, run_data in self._iter_runs():
            if fname == filename and rk == run_key:
                node = run_data
                break
        if node is None:
            return False

        log_copy = dict(log)
        log_copy.setdefault("Device", "Unlabelled")
        log_copy.setdefault("Subdevice", "SD0")
        log_copy.setdefault("RunID", run_key)

        gui_path = find_gui_log_file(self.folder)
        if gui_path is None:
            source = find_log_file(self.folder)
            gui_path = (gui_log_path(source) if source is not None
                        else self.folder / "_LOGBOOK_GUI.json")

        try:
            if gui_path.exists():
                with open(gui_path, encoding="utf-8-sig") as f:
                    gui_data = json.load(f)
            else:
                gui_data = {}
            gui_data.setdefault(filename, {})[run_key] = log_copy
            gui_data.setdefault("_meta", {"structure_version": 2})
            with open(gui_path, "w", encoding="utf-8") as f:
                json.dump(gui_data, f, indent=2,
                          ensure_ascii=False, default=str)
        except (OSError, json.JSONDecodeError):
            return False

        node["LOG"] = dict(log_copy)

        self._data.setdefault("_meta", {})
        self._data["_meta"]["log_fingerprint"] = _log_fingerprint(self.folder)
        self._data["_meta"]["structure_version"] = 2
        save_device_data(self.folder, self._data)

        for lf in self._loaded_files.values():
            if Path(lf.path).name != filename:
                continue
            for meas in lf.measurements:
                if meas.metadata.get("run_key") == run_key:
                    meas.log = dict(log_copy)
                    meas.comment = log_copy.get("Comment", "")

        return True

    def reload(self, force=False, compare=False, overwrite_existing=True) -> None:
        """
        Re-read (or re-build) the pkl from disk and drop every cached
        LoadedFile. Call after any operation that mutates the pkl on disk
        outside this store (Force-rebuild, Full-sync, LOG migration).
        """
        self._loaded_files.clear()
        self.problems.clear()
        self._data = build_device_data(
            self.folder,
            force_reload=force,
            compare=compare,
            overwrite_existing=overwrite_existing,
            problems=self.problems,
        )

    def invalidate_file(self, path: Path) -> None:
        """Drop one file's cached LoadedFile (rarely needed)."""
        self._loaded_files.pop(Path(path).resolve(), None)

def _remove_run_from_log_tree(obj, run_key: str) -> bool:
    """Recursively remove any occurrence of run_key from a nested
    log dict (numports → device → subdevice → run → info). Returns
    True if it was found and removed."""
    if isinstance(obj, dict):
        if run_key in obj:
            del obj[run_key]
            return True
        for v in list(obj.values()):
            if _remove_run_from_log_tree(v, run_key):
                return True
    return False   

         
"""
################################################################### 
###         DATA HANDLING, LOADING, AND CATEGORISATION            #
###################################################################
""" 

class DataSource(Protocol):
    name: str  # "palmsens", "keithley"

    def can_load(self, path: Path) -> bool: ...

    def load(self, path: Path, **kwargs) -> LoadedFile: ...

    def list_measurements(self, path: Path) -> list[tuple[int, str]]:
        """Cheap peek — used to populate the tree without loading curves."""
        ...

    def peek_classified(
        self, path: Path
    ) -> list[tuple[int, str, Optional[str], Optional[str]]]:
        """Cheap peek that also returns per-measurement device/subdevice.

        Return value: [(measurement_id, title, device, subdevice), …].

        `device` / `subdevice` may be None for a source with no notion of
        them (e.g. PalmSens has no logbook). The classified tree builder
        falls back to the file-level regex classification in that case.

        Must be cheap enough to call during tree rebuild — i.e. must NOT
        extract curve arrays. Keithley implements it via FolderStore.peek
        plus a log-dict read; PalmSens implements it via list_measurements.
        """
        ...

    def log_field_names(self) -> list[str]:
        """Canonical field order for this source's logbook.

        Should list fields that are guaranteed to be meaningful for
        this source (Device, Subdevice, SMU1..4, SMU Order, …). Fields
        listed here are rendered as empty editor widgets if missing
        from the actual log dict, so the user can fill them in.

        Comment is excluded — the GUI always renders it separately.
        """

    def readonly_log_fields(self) -> set[str]:
        """Subset of log_field_names() the user cannot edit.

        Identity fields: RunID for Keithley, Timestamp for PalmSens.
        """
        
def _load_pssession(path):
    """Parse a .pssession file into a list of pypalmsens measurement objects.

    Local to Data_Containers so PalmSensSource does not depend on
    DMUI_v2.load_session_file (which lives in the GUI layer and is not
    importable here). The `pypalmsens` import is deferred so this module
    loads cleanly on machines without pypalmsens installed, as long as
    no one actually calls the helper.
    """
    filepath = Path(path)
    return ps.load_session_file(filepath)


class PalmSensSource:
    """
    PalmSens .pssession source.

    Source with same format as KeithleySource so they can join the data king, togetherrrr, as familyyyy
    
    PyPalmsens does something interesting with the data that makes writing this a bit more difficult. 
    For normal CV data, we can simply: 
        SESSIONDATA = ps.load_session_file(filepath) (we assume SESSIONDATA[0] is a CV, and SESSIONDATA[1] is an EIS)
        CURVE1 = SESSIONDATA[0].curves[0]; CURVE2 = SESSIONDATA[0].curves[1] etc.
        But if the data is e.g. Electrochemical impedance spectroscopy (EIS) then we must construct the curve objects on the fly.
        DataSet = SESSIONDATA[1].dataset
        DataSet.arrays() gives you a list of all "arrays" and from here, you could either get the names and do
        DataSet.curve("Current","Potential") which we can now plot, but this will give such a huge number of permutations it's not wise
        
        Instead, we can serialise the data like this:
        DataDict    = {ds.name:{"unit":ds.unit,"data":ds.to_numpy()} for ds in DataSet.arrays()} 
        
        And now we can have default combinations of plots instead, with "Template" being an option to choose different data? Doing it this way also saves the unit, but we end up not reading "curve" data instead...

    pypalmsens always exposes:
      dat.title
      dat.timestamp
      dat.n_curves
      dat.curves                → list of Curve objects
      dat._psmeasurement.Method.Notes   → comment
      dat.device                → object; public attrs = per-run metadata

    Curve objects expose (via helpers in Plotting_Tools):
      curve_to_xy(c)            → (x, y) arrays
      curve_display_name(c)     → human label
      c.x_unit, c.y_unit

    Session parsing is cached by (path, mtime), so `peek_classified()`
    (called on every tree rebuild) and `load()` (called when the user
    clicks a measurement) share one `_load_pssession()` call per session.
    A file whose parse raises yields an empty session list rather than
    propagating — so a corrupt .pssession still appears in the tree
    (with zero measurements) instead of silently vanishing.
    """
    name = "palmsens"

    def __init__(self):
        self._session_cache: dict[Path, tuple[float, list]] = {}

    def can_load(self, path: Path) -> bool:
        return path.suffix.lower() == ".pssession"

    # -- logbook schema -----------------------------------------------------

    def log_field_names(self) -> list[str]:
        """PalmSens has no per-run logbook; nothing extra to fill in.
        Comment is handled separately by the GUI."""
        return []

    def readonly_log_fields(self) -> set[str]:
        return {"RunID", "Timestamp"}

    # -- session cache ------------------------------------------------------

    def _sessions(self, path: Path) -> list:
        """Return the parsed pypalmsens session list for `path`, cached
        by (resolved path, mtime). A parse failure is recorded as an
        empty list so callers don't have to guard."""
        path = Path(path).resolve()
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return []

        hit = self._session_cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]

        try:
            DATA = _load_pssession(path)
        except Exception as exc:
            logger.warning(
                f"PalmSens: failed to parse {path.name}: {exc}")
            DATA = []

        self._session_cache[path] = (mtime, DATA)
        return DATA

    # -- cheap peek ---------------------------------------------------------

    def list_measurements(self, path: Path) -> list[tuple[int, str]]:
        """Cheap listing. pypalmsens has no lazy API, but the session
        cache ensures one parse is shared with the subsequent load()."""
        DATA = self._sessions(path)
        out: list[tuple[int, str]] = []
        for i, dat in enumerate(DATA):
            try:
                title = getattr(dat, "title", "") or path.stem
                n = int(getattr(dat, "n_curves", 0) or 0)
                label = (f"{title} ({n} curve{'s' if n != 1 else ''})"
                         if n else title)
            except Exception:
                label = f"measurement {i}"
            out.append((i, label))
        return out

    def peek_classified(self, path: Path):
        """PalmSens has no per-run device/subdevice in the logbook sense;
        return None to let the classified tree fall back to the
        file-level regex classifier."""
        return [(mid, title, None, None)
                for mid, title in self.list_measurements(path)]

    # -- full load ----------------------------------------------------------

    def load(self, path: Path, **kwargs) -> LoadedFile:
        DATA = self._sessions(path)
        measurements: list[Measurement] = []
        for i, dat in enumerate(DATA):
            try:
                measurements.append(self._build_measurement(path, i, dat))
            except Exception as exc:
                # One malformed measurement must not blank the whole file.
                logger.warning(
                    f"PalmSens: skipping measurement {i} in "
                    f"{path.name}: {exc}")
        return LoadedFile(
            path=Path(path),
            source_type=self.name,
            measurements=measurements,
            group=None,
            subdevice=None,
            device_data=None,
            pkl_path=None,
            folder_store=None,
        )

    # -- measurement builder ------------------------------------------------

    def _build_measurement(
        self, path: Path, i: int, dat
    ) -> Measurement:
        curves: list[CurveData] = []
        columns: dict[str, np.ndarray] = {}
        column_units: dict[str, str] = {}

        for ci, c in enumerate(getattr(dat, "curves", []) or []):
            try:
                x, y = curve_to_xy(c)
            except Exception:
                continue
            if x is None or y is None:
                continue
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            if x.size == 0 or y.size == 0:
                continue

            x_unit = getattr(c, "x_unit", "") or ""
            y_unit = getattr(c, "y_unit", "") or ""
            raw_name = (curve_display_name(c)
                        or getattr(c, "name", "")
                        or f"curve{ci + 1}")

            # Column keys mirror Keithley's "a|b" source_key convention.
            xk = self._col_key(raw_name, "x", columns)
            yk = self._col_key(raw_name, "y", columns)
            columns[xk] = x
            columns[yk] = y
            column_units[xk] = x_unit
            column_units[yk] = y_unit

            curves.append(CurveData(
                name=raw_name,
                x=x, y=y,
                x_unit=x_unit,
                y_unit=y_unit,
                source_key=f"{xk}|{yk}",
                segments=None,      # PalmSens has no sweep segments
            ))

        # -- comment / log ---------------------------------------------
        notes = ""
        try:
            notes = getattr(dat._psmeasurement.Method, "Notes", "") or ""
        except Exception:
            pass

        log: dict = {"RunID": str(i)}
        if notes:
            log["Comment"] = notes

        # -- run_info: driven by dat.device's public attributes --------
        # The old plot_psense showed this is the ONLY structured per-run
        # metadata PalmSens gives us, so it's what we surface.
        device_fields = self._device_public_fields(dat)
        run_info: dict = {}
        if device_fields:
            # Join identical to the old plotter, for parity with printed
            # output users already recognise.
            run_info["Device"] = "_".join(
                str(v) for v in device_fields.values())
        ts = getattr(dat, "timestamp", "")
        if ts:
            run_info["Timestamp"] = str(ts)

        # -- raw_info: everything, structured --------------------------
        raw_info: dict = {
            "title":     str(getattr(dat, "title", "") or ""),
            "timestamp": str(getattr(dat, "timestamp", "") or ""),
            "n_curves":  int(getattr(dat, "n_curves", 0) or 0),
            "device":    device_fields,
        }
        try:
            method_vars = {
                k: (v if isinstance(v, (str, int, float, bool))
                    else str(v))
                for k, v in vars(dat._psmeasurement.Method).items()
                if not k.startswith("_")
            }
            if method_vars:
                raw_info["method"] = method_vars
        except Exception:
            pass

        try:
            raw_info["curves"] = [
                {
                    "name":     str(curve_display_name(c)),
                    "x_unit":   getattr(c, "x_unit", ""),
                    "y_unit":   getattr(c, "y_unit", ""),
                    "n_points": int(len(getattr(c, "x", []) or [])),
                }
                for c in (getattr(dat, "curves", []) or [])
            ]
        except Exception:
            pass

        return Measurement(
            measurement_id=i,
            title=(getattr(dat, "title", "") or f"{path.stem}::{i}"),
            timestamp=str(getattr(dat, "timestamp", "") or ""),
            comment=notes,
            curves=curves,
            metadata={
                "run_key": str(i),
                "source_file": str(path),
                "source_type": self.name,
            },
            log=log,
            run_info=run_info,
            raw_info=raw_info,
            columns=columns,
            column_units=column_units,
            segments=[],
        )

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _device_public_fields(dat) -> dict:
        """Return {attr: str(value)} for dat.device's public attributes.

        Mirrors the old plot_psense line:
            dir(dat.device) if "_" not in attr
        Values are stringified because the underlying protobuf fields
        aren't always JSON-serialisable.
        """
        out: dict = {}
        try:
            dev = getattr(dat, "device", None)
            if dev is None:
                return out
            for attr in dir(dev):
                if attr.startswith("_"):
                    continue
                try:
                    val = getattr(dev, attr)
                except Exception:
                    continue
                if callable(val):
                    continue           # skip methods
                out[attr] = str(val)
        except Exception:
            pass
        return out

    @staticmethod
    def _col_key(raw_name: str, axis: str, existing: dict) -> str:
        """De-duplicated column key, e.g. 'Current (y)' or 'Current (y) #2'."""
        base = f"{raw_name} ({axis})"
        if base not in existing:
            return base
        n = 2
        while f"{base} #{n}" in existing:
            n += 1
        return f"{base} #{n}"
    
class KeithleySource:
    name = "keithley"

    def can_load(self, path: Path) -> bool:
        return path.suffix.lower() == ".xls" and "LOG" not in path.stem.upper()

    def load(self, path: Path, **kwargs) -> LoadedFile:
        store = get_folder_store(
            path.parent, self.name, self._build_measurement,
        )
        return store.load_file(path)

    def list_measurements(self, path: Path) -> list[tuple[int, str]]:
        store = get_folder_store(
            path.parent, self.name, self._build_measurement,
        )
        return store.peek(path.name)
    
    def peek_classified(self, path: Path):
        store = get_folder_store(path.parent, self.name, self._build_measurement)
        return store.peek_classified(path.name)
    # -- measurement builder (unchanged logic, now called by FolderStore) --
    
    def log_field_names(self) -> list[str]:
        return [
            "Device", "Subdevice",
            "SMU1", "SMU2", "SMU3", "SMU4",
            "SMU Order", "Light Microscope",
        ]
    
    def readonly_log_fields(self) -> set[str]:
        return {"RunID"}
    
    def _build_measurement(self, i: int, run_key: str,
                           run_data: dict) -> Measurement:
        settings = run_data.get("Settings", {}) or {}
        log      = run_data.get("LOG", {}) or {}

        _SKIP = {
            "Data directory", "column_order", "applied_cols",
            "measured_cols", "applied_col", "measured_col",
            "sweep_segments", "Settings", "_sheet_name", "_run_key",
            "filename", "LOG", "emitter", "detector",
        }
        columns: dict[str, np.ndarray] = {}
        for col_name, col_val in run_data.items():
            if col_name in _SKIP:
                continue
            try:
                arr = np.asarray(col_val, dtype=float)
            except (TypeError, ValueError):
                continue
            if arr.size:
                columns[col_name] = arr

        t = run_data.get("Time")
        if t is not None:
            try:
                t_arr = np.asarray(t, dtype=float)
                if t_arr.size:
                    columns["Time"] = t_arr
            except (TypeError, ValueError):
                pass

        column_units = self._infer_column_units(columns, settings)

        raw_segs = run_data.get("sweep_segments", []) or []
        measurement_segments = [list(s) for s in raw_segs]

        # Curated view for the Data Info tab. Handful of fields users will care about
        # Everything else is available in raw_info 
        run_info = {}
        for key in ("Test Name", "Operation Mode",
                    "Execution Time", "Instrument"):
            v = settings.get(key)
            if v is not None:
                run_info[key] = v

        # "Last Executed"  fall back to the wall-clock execution time so the row is never silently absent.
        last_executed = (
            settings.get("Last Executed")
            or settings.get("Date")
            or settings.get("Execution Time")
        )
        if last_executed:
            run_info["Last Executed"] = last_executed

        # Full Settings dict, deep-copied so the Measurement owns its
        # own copy (the pkl dict is a sibling reference and shouldn't
        # be edited by the GUI via this path).
        try:
            raw_info = copy.deepcopy(settings)
        except Exception:
            raw_info = dict(settings)

        return Measurement(
            measurement_id=i,
            title=f"{run_key}: {settings.get('Test Name', '')}".strip(": "),
            timestamp=settings.get("Execution Time", ""),
            comment=log.get("Comment", ""),
            curves=self._extract_curves(run_data),
            metadata={"run_key": run_key, "settings": settings},
            log=log,
            run_info=run_info,
            raw_info=raw_info,
            columns=columns,
            column_units=column_units,
            segments=measurement_segments,
        )

    def _infer_column_units(self, columns: dict, settings: dict) -> dict:
        """Best-effort unit per raw column, from name + Operation Mode."""
        units: dict[str, str] = {}
        if "Time" in columns:
            units["Time"] = "s"

        op_modes = settings.get("Operation Mode", []) or []
        if isinstance(op_modes, str):
            op_modes = [op_modes]
        colnames = settings.get("Colname", []) or []
        if isinstance(colnames, str):
            colnames = [colnames]
        for idx, name in enumerate(colnames):
            if name not in columns:
                continue
            op = str(op_modes[idx]).lower() if idx < len(op_modes) else ""
            if "voltage" in op:   units[name] = "V"
            elif "current" in op: units[name] = "A"

        for name in columns:
            if name in units:
                continue
            lname = name.lower()
            if "current" in lname:               units[name] = "A"
            elif "volt" in lname or lname == "v": units[name] = "V"
            elif "time" in lname:                units[name] = "s"
            elif "resist" in lname:              units[name] = "Ω"
            else:                                units[name] = ""
        return units


    def _extract_curves(self, run_data: dict) -> list[CurveData]:
        curves = []
        applied  = run_data.get("applied_cols",  []) or []
        measured = run_data.get("measured_cols", []) or []
        settings = run_data.get("Settings", {}) or {}
    
        # Segment boundaries — None means "not segmented" (single sweep)
        raw_segments = run_data.get("sweep_segments", []) or []
        segments = [list(s) for s in raw_segments] if len(raw_segments) > 1 else None
    
        colnames = settings.get("Colname", []) or []
        if isinstance(colnames, str):
            colnames = [colnames]
    
        op_modes = settings.get("Operation Mode", []) or []
        if isinstance(op_modes, str):
            op_modes = [op_modes]
    
        for idx, (a_col, m_col) in enumerate(zip(applied, measured)):
            x = np.asarray(run_data.get(a_col, []), dtype=float)
            y = np.asarray(run_data.get(m_col, []), dtype=float)
            if x.size == 0 or y.size == 0:
                continue
    
            x_unit, y_unit = self._infer_units(m_col, op_modes, idx)
    
            if idx < len(colnames) and colnames[idx]:
                disp = str(colnames[idx])
            else:
                disp = f"sweep{idx + 1}"
    
            curves.append(CurveData(
                name=disp, x=x, y=y,
                x_unit=x_unit, y_unit=y_unit,
                source_key=f"{a_col}|{m_col}",
                segments=[list(s) for s in segments] if segments else None,
            ))
    
        if not curves and "voltage" in run_data and "current" in run_data:
            curves.append(CurveData(
                name="sweep1",
                x=np.asarray(run_data["voltage"], dtype=float),
                y=np.asarray(run_data["current"], dtype=float),
                x_unit="V", y_unit="A",
                source_key="voltage|current",
                segments=[list(s) for s in segments] if segments else None,
            ))
        return curves
    
    
    @staticmethod
    def _infer_units(m_col: str, op_modes: list, idx: int) -> tuple[str, str]:
        m = str(m_col).lower()
        if   "current" in m: y_unit = "A"
        elif "volt"    in m: y_unit = "V"
        elif "time"    in m: y_unit = "s"
        elif "resist"  in m: y_unit = "Ω"
        else:                y_unit = ""
    
        op = ""
        if idx < len(op_modes):
            op = str(op_modes[idx]).lower()
        else:
            for candidate in op_modes:
                if "sweep" in str(candidate).lower():
                    op = str(candidate).lower()
                    break
    
        if   "voltage" in op: x_unit = "V"
        elif "current" in op: x_unit = "A"
        elif y_unit == "A":   x_unit = "V"
        elif y_unit == "V":   x_unit = "A"
        else:                 x_unit = "V"
    
        # Guard: x and y cannot both be V or both be A on a source-measure pair.
        # A contradictory record means the raw data is suspect; prefer the
        # measured column's unit for y, and mark x as unknown rather than lie.
        if x_unit == y_unit and x_unit in ("V", "A"):
            x_unit = ""
    
        return x_unit, y_unit

    def list_measurements(self, path: Path) -> list[tuple[int, str]]:
        lf = self.load(path)
        return [(m.measurement_id, m.title) for m in lf.measurements]

class DataSourceRegistry:
    def __init__(self):
        self._sources: list[DataSource] = []

    def register(self, src: DataSource):
        self._sources.append(src)

    def find(self, path: Path) -> Optional[DataSource]:
        for s in self._sources:
            if s.can_load(path):
                return s
        return None

    def load(self, path: Path, **kw) -> LoadedFile:
        src = self.find(path)
        if src is None:
            raise ValueError(f"No data source can load {path}")
        return src.load(path, **kw)

def find_measurement_folders(root: Path, registry) -> list[Path]:
    """Walk `root` recursively and return every folder that directly
    contains at least one file a source in `registry` can load."""
    root = Path(root).resolve()
    if not root.is_dir():
        return []

    hits: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_dir():
            continue
        try:
            for f in p.iterdir():
                if not f.is_file():
                    continue
                try:
                    if registry.find(f) is not None:
                        hits.append(p)
                        break
                except Exception:
                    continue
        except OSError:
            continue
    hits.sort()
    return hits