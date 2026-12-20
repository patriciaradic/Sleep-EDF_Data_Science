"""Zajedničke funkcije za Sleep-EDF projekt: parsiranje imena, metapodaci,
hipnogrami, epohiranje signala.

Ovo je točka spajanja između svih faza. Sve bilježnice koriste ove funkcije
kako se učitavanje i epohiranje ne bi razlikovali među članovima tima.

Konvencije
----------
* Epoha = 30 s, indeks epohe je pozicija u cijeloj snimci (epoha 0 počinje u
  t = 0 PSG datoteke).
* Kodovi faza: W=0, N1=1, N2=2, N3=3 (faze 3 i 4 spojene), REM=4,
  nepoznato (``?``, ``Movement time``, rupe) = -1.
* Ispitanik je jedinstven po ``subject_key`` (npr. ``SC00``, ``ST01``),
  jer se brojevi ispitanika u SC i ST ponavljaju. Podjela na train/test
  mora se raditi po ``subject_key``.
"""
from __future__ import annotations

import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

mne.set_log_level("ERROR")

# --------------------------------------------------------------------------- #
# Konstante
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "sleep-edf-database-expanded-1.0.0"
CACHE_DIR = PROJECT_ROOT / "cache"

RANDOM_STATE = 42
SFREQ = 100.0
EPOCH_SEC = 30
EPOCH_SAMPLES = int(SFREQ * EPOCH_SEC)  # 3000
EEG_CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz")

UNKNOWN = -1
STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,  # N3 = stage 3 + stage 4
    "Sleep stage R": 4,
    # "Sleep stage ?" i "Movement time" -> UNKNOWN (isključuju se)
}
STAGE_NAMES = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
STAGE_ORDER = ["W", "N1", "N2", "N3", "REM"]

# Frekvencijski pojasevi (Hz) za Fazu 3 i PSD grafove
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}

_NAME_RE = re.compile(
    r"^(?P<cohort>SC|ST)(?P<series>\d)(?P<subject>\d{2})(?P<night>\d)"
    r"(?P<tech>\w)(?P<rest>\w)-(?P<kind>PSG|Hypnogram)\.edf$"
)


# --------------------------------------------------------------------------- #
# Tablica snimki
# --------------------------------------------------------------------------- #
def parse_record_name(path: str | Path) -> dict:
    """``SC4001E0-PSG.edf`` -> kohorta, ispitanik, noć, vrsta datoteke.

    Ispitanik je ``ss`` (dvije znamenke), a noć ``N`` u ``SC4ssNE0``.
    Prefiks od 6 znakova (``SC4001``) isti je za PSG i hipnogram, dok se
    sufiks hipnograma razlikuje (EC/EH/EJ/EP), pa se parovi spajaju po prefiksu.
    """
    name = Path(path).name
    m = _NAME_RE.match(name)
    if m is None:
        raise ValueError(f"Neočekivano ime datoteke: {name}")
    cohort = m["cohort"]
    subject = int(m["subject"])
    return {
        "prefix": name[:6],
        "cohort": cohort,
        "subject_id": subject,
        "subject_key": f"{cohort}{subject:02d}",
        "night": int(m["night"]),
        "kind": m["kind"],
    }


def build_records_table(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Jedan redak po snimci (PSG + hipnogram) za SC i ST."""
    folders = {"SC": data_dir / "sleep-cassette", "ST": data_dir / "sleep-telemetry"}
    rows: dict[str, dict] = {}
    for folder in folders.values():
        for f in sorted(folder.glob("*.edf")):
            info = parse_record_name(f)
            rec = rows.setdefault(
                info["prefix"],
                {k: info[k] for k in ("prefix", "cohort", "subject_id", "subject_key", "night")},
            )
            rec["psg_path" if info["kind"] == "PSG" else "hyp_path"] = f

    df = pd.DataFrame(rows.values()).rename(columns={"prefix": "record_id"})
    incomplete = df[df[["psg_path", "hyp_path"]].isna().any(axis=1)]
    if len(incomplete):
        raise RuntimeError(f"Snimke bez PSG ili hipnograma: {incomplete['record_id'].tolist()}")
    return df.sort_values(["cohort", "subject_id", "night"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Metapodaci ispitanika (xls)
# --------------------------------------------------------------------------- #
def load_subject_metadata(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vraća (sc_meta, st_meta), oboje u formatu: jedan redak po snimci.

    SC: subject_id, night, age, sex_raw, lights_off.
    ST: subject_id, night, age, sex_raw, condition (placebo/temazepam), lights_off.

    ``sex_raw`` je neizmijenjen kod iz Excela, a ``sex`` je ujednačen u M/F.
    Kodiranje se razlikuje među kohortama: SC F=1, M=2; ST M=1, F=2.
    """
    sc = pd.read_excel(data_dir / "SC-subjects.xls")
    sc.columns = ["subject_id", "night", "age", "sex_raw", "lights_off"]
    sc["sex"] = sc["sex_raw"].map({1: "F", 2: "M"})

    # ST ima dvoredno zaglavlje, a noći placebo i temazepam su u zasebnim stupcima
    st = pd.read_excel(data_dir / "ST-subjects.xls", header=None, skiprows=2)
    st = st.iloc[:, :7]
    st.columns = ["subject_id", "age", "sex_raw", "night_placebo", "lights_off_placebo",
                  "night_temazepam", "lights_off_temazepam"]
    st = st.dropna(subset=["subject_id"])
    parts = []
    for cond in ("placebo", "temazepam"):
        p = st[["subject_id", "age", "sex_raw", f"night_{cond}", f"lights_off_{cond}"]].copy()
        p.columns = ["subject_id", "age", "sex_raw", "night", "lights_off"]
        p["condition"] = cond
        parts.append(p)
    st_long = pd.concat(parts, ignore_index=True)
    for col in ("subject_id", "night", "age", "sex_raw"):
        st_long[col] = st_long[col].astype(int)
    st_long["sex"] = st_long["sex_raw"].map({1: "M", 2: "F"})
    return sc, st_long.sort_values(["subject_id", "night"]).reset_index(drop=True)


def attach_metadata(records: pd.DataFrame, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Dodaje age, sex_raw, lights_off (i condition za ST) u tablicu snimki."""
    sc, st = load_subject_metadata(data_dir)
    out = []
    for cohort, meta in (("SC", sc), ("ST", st)):
        part = records[records["cohort"] == cohort].merge(
            meta, on=["subject_id", "night"], how="left", validate="one_to_one"
        )
        out.append(part)
    df = pd.concat(out, ignore_index=True)
    if "condition" in df:
        # "none" (ne "n/a": pandas "n/a" pri čitanju CSV-a pretvara u NaN)
        df["condition"] = df["condition"].fillna("none")
    return df.sort_values(["cohort", "subject_id", "night"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Zaglavlja (brzo, bez učitavanja signala)
# --------------------------------------------------------------------------- #
def scan_record(psg_path: Path, hyp_path: Path) -> dict:
    """Trajanje, fs, kanali i poravnanje hipnograma s PSG-om, bez učitavanja signala."""
    raw = mne.io.read_raw_edf(psg_path, preload=False)
    ann = mne.read_annotations(hyp_path)
    sfreq = raw.info["sfreq"]
    duration_s = raw.n_times / sfreq

    # Hipnogram može imati drugačiji referentni početak od PSG-a
    offset = 0.0
    if ann.orig_time is not None and raw.info["meas_date"] is not None:
        offset = (ann.orig_time - raw.info["meas_date"]).total_seconds()
    onsets = ann.onset + offset
    return {
        "sfreq": sfreq,
        "duration_s": duration_s,
        "n_channels": len(raw.ch_names),
        "has_eeg": all(c in raw.ch_names for c in EEG_CHANNELS),
        "n_annotations": len(ann),
        "hyp_offset_s": offset,
        "hyp_end_s": float((onsets + ann.duration).max()) if len(ann) else 0.0,
        "onsets_on_epoch_grid": bool(np.allclose(onsets % EPOCH_SEC, 0)),
    }


def scan_records(records: pd.DataFrame) -> pd.DataFrame:
    """Pokreće ``scan_record`` nad svim snimkama i dodaje stupce tablici."""
    from tqdm.auto import tqdm

    info = [scan_record(r.psg_path, r.hyp_path) for r in tqdm(records.itertuples(), total=len(records))]
    out = pd.concat([records.reset_index(drop=True), pd.DataFrame(info)], axis=1)
    out["duration_h"] = out["duration_s"] / 3600
    return out


def load_records(cache: bool = True) -> pd.DataFrame:
    """Tablica snimki s metapodacima i podacima iz zaglavlja (zaglavlja se
    spremaju u ``cache/records_scan.csv``, pa je ponovno učitavanje brzo)."""
    records = attach_metadata(build_records_table())
    path = CACHE_DIR / "records_scan.csv"
    cols = ["sfreq", "duration_s", "duration_h", "n_channels", "has_eeg",
            "n_annotations", "hyp_offset_s", "hyp_end_s", "onsets_on_epoch_grid"]
    if cache and path.exists():
        scan = pd.read_csv(path)
    else:
        scan = scan_records(records)[["record_id", *cols]]
        if cache:
            CACHE_DIR.mkdir(exist_ok=True)
            scan.to_csv(path, index=False)
    return records.merge(scan, on="record_id", validate="one_to_one")


# --------------------------------------------------------------------------- #
# Hipnogram -> oznake po epohama
# --------------------------------------------------------------------------- #
def epoch_labels(hyp_path: Path, duration_s: float, hyp_offset_s: float = 0.0) -> np.ndarray:
    """Razvija segmente hipnograma u oznake po epohi od 30 s.

    Duljina niza = broj *cijelih* epoha u PSG-u. Što hipnogram ne pokriva ili
    nije poznato (``?``, ``Movement time``) dobiva ``UNKNOWN`` (-1). Oznake koje
    prelaze kraj signala se odrezuju.
    """
    ann = mne.read_annotations(hyp_path)
    n_epochs = int(duration_s // EPOCH_SEC)
    labels = np.full(n_epochs, UNKNOWN, dtype=np.int8)
    for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
        code = STAGE_MAP.get(desc, UNKNOWN)
        i0 = int(round((onset + hyp_offset_s) / EPOCH_SEC))
        i1 = min(n_epochs, i0 + int(round(dur / EPOCH_SEC)))
        if i0 < n_epochs:
            labels[i0:i1] = code
    return labels


def trim_wake(labels: np.ndarray, margin_min: float = 30.0) -> tuple[int, int]:
    """Raspon epoha ``[start, stop)`` koji zadržava ``margin_min`` minuta wakea
    prije prvog i poslije zadnjeg sna (N1/N2/N3/REM). Ako sna nema, ``(0, 0)``."""
    sleep = np.flatnonzero(labels >= 1)
    if sleep.size == 0:
        return 0, 0
    margin = int(round(margin_min * 60 / EPOCH_SEC))
    return max(0, int(sleep[0]) - margin), min(len(labels), int(sleep[-1]) + 1 + margin)


# --------------------------------------------------------------------------- #
# Signal
# --------------------------------------------------------------------------- #
def load_epochs(
    psg_path: Path,
    hyp_path: Path,
    channels: tuple[str, ...] = EEG_CHANNELS,
    band: tuple[float, float] | None = None,
    trim_margin_min: float | None = 30.0,
    drop_unknown: bool = True,
) -> dict:
    """Učitava jednu snimku kao epohe od 30 s.

    Parametri
    ---------
    band : (l_freq, h_freq) ili None. Filtriranje (npr. (0.3, 35.)) radi se nad
        već skraćenim signalom, pa se ne filtrira 20 h wakea.
    trim_margin_min : koliko minuta wakea zadržati oko sna. ``None`` = ne skraćuj.
    drop_unknown : izbaci epohe ``?``/Movement time/bez oznake.

    Vraća dict: ``X`` (n_epoha, n_kanala, 3000, float32, µV), ``y`` (kodovi faza),
    ``epoch_idx`` (indeks epohe u cijeloj snimci) i ``channels``.
    """
    raw = mne.io.read_raw_edf(psg_path, include=list(channels), preload=False)
    sfreq = raw.info["sfreq"]
    if sfreq != SFREQ:
        raise ValueError(f"{Path(psg_path).name}: očekivano {SFREQ} Hz, dobiveno {sfreq} Hz")

    labels = epoch_labels(hyp_path, raw.n_times / sfreq, _hyp_offset(raw, hyp_path))
    start, stop = (0, len(labels)) if trim_margin_min is None else trim_wake(labels, trim_margin_min)
    if stop <= start:
        return {"X": np.empty((0, len(channels), EPOCH_SAMPLES), np.float32),
                "y": np.empty(0, np.int8), "epoch_idx": np.empty(0, int), "channels": list(channels)}

    raw.crop(tmin=start * EPOCH_SEC, tmax=stop * EPOCH_SEC - 1 / sfreq, include_tmax=True)
    raw.load_data()
    if band is not None:
        raw.filter(l_freq=band[0], h_freq=band[1], verbose=False)

    n = stop - start
    data = raw.get_data()[:, : n * EPOCH_SAMPLES] * 1e6  # V -> µV
    X = data.reshape(len(channels), n, EPOCH_SAMPLES).transpose(1, 0, 2).astype(np.float32)
    y = labels[start:stop]
    idx = np.arange(start, stop)
    if drop_unknown:
        keep = y != UNKNOWN
        X, y, idx = X[keep], y[keep], idx[keep]
    return {"X": X, "y": y, "epoch_idx": idx, "channels": list(channels)}


def _hyp_offset(raw: mne.io.BaseRaw, hyp_path: Path) -> float:
    ann = mne.read_annotations(hyp_path)
    if ann.orig_time is None or raw.info["meas_date"] is None:
        return 0.0
    return (ann.orig_time - raw.info["meas_date"]).total_seconds()


def epoch_psd(X: np.ndarray, sfreq: float = SFREQ, fmax: float = 40.0, nperseg: int = 256):
    """Welchov PSD po epohi i kanalu. Vraća ``freqs`` i ``psd`` oblika (n, kanala, f)."""
    freqs, psd = welch(X, fs=sfreq, nperseg=nperseg, axis=-1)
    keep = freqs <= fmax
    return freqs[keep], psd[..., keep]


def band_power(freqs: np.ndarray, psd: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Integral PSD-a u pojasu ``band`` (trapez), po epohi i kanalu."""
    m = (freqs >= band[0]) & (freqs < band[1])
    return np.trapezoid(psd[..., m], freqs[m], axis=-1)
