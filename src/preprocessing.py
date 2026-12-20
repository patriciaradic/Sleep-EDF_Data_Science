"""Faza 2: predobrada. Indeks epoha s mjerama kvalitete, detekcija artefakata,
provjera duplikata.

Signali se NE spremaju (oko 2,4 GB za sve epohe). Umjesto toga se gradi
*indeks epoha* (jedan redak po epohi, bez signala) s oznakama i mjerama
kvalitete.

Varijabilno skraćivanje wakea
-----------------------------
Indeks se gradi na **nadskupu** s najvećom marginom (``MAX_MARGIN_MIN`` = 40 min
wakea prije prvog i poslije zadnjeg sna). Svaka epoha ima ``before_onset`` i
``after_offset``: koliko je epoha udaljena od sna (0 = unutar razdoblja sna).
Stvarna margina je nasumična po snimci, zasebno za početak i kraj, jednoliko u
rasponu ``MARGIN_RANGE_MIN`` (10 do 40 min), s fiksnim seedom (``draw_margins``).
``select_epochs`` je jeftin filter nad nadskupom, pa se značajke (Faza 3)
računaju jednom, a margine se mogu mijenjati bez ponovnog čitanja EDF-a.

Zašto nasumična margina: pri fiksnoj margini svaki niz počinje i završava s
jednakim brojem W epoha, što vremenski model (HMM, kontekstne značajke) može
naučiti kao pokazatelj položaja u snimci.

Vremenski kontinuitet
---------------------
Epohe izbačene zbog ``?``, ``M``, rupe u hipnogramu ili artefakta ostavljaju
rupu u nizu. ``add_segments`` dodjeljuje oznaku ``segment`` svakom
neprekinutom nizu epoha (susjedne ``epoch_idx`` unutar iste snimke). Za HMM i
kontekstne značajke susjedi su samo epohe iz istog segmenta.
"""
from __future__ import annotations

import hashlib
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import sleep_io as sio

FILTER_BAND = (0.3, 35.0)  # Hz
MAX_MARGIN_MIN = 40.0  # nadskup: najveća margina wakea oko sna (minuta)
MARGIN_RANGE_MIN = (10.0, 40.0)  # raspon nasumične margine (minuta)
FLAT_EPS_UV = 1e-3  # |razlika susjednih uzoraka| ispod toga = ravan signal


def epoch_quality(X: np.ndarray) -> pd.DataFrame:
    """Mjere kvalitete po epohi i kanalu (X: n x kanala x uzoraka, µV).

    ptp = max - min, std, maxabs = max |x|, flat = udio uzoraka s |diff| < 1e-3 µV
    (ravan/zasićen signal), n_nan = broj NaN vrijednosti u epohi.
    """
    n, n_ch, _ = X.shape
    out = {"n_nan": np.isnan(X).sum(axis=(1, 2))}
    for c in range(n_ch):
        x = X[:, c, :]
        out[f"ptp_{c}"] = np.nanmax(x, axis=1) - np.nanmin(x, axis=1)
        out[f"std_{c}"] = np.nanstd(x, axis=1)
        out[f"maxabs_{c}"] = np.nanmax(np.abs(x), axis=1)
        out[f"flat_{c}"] = (np.abs(np.diff(x, axis=1)) < FLAT_EPS_UV).mean(axis=1)
    return pd.DataFrame(out)


def epoch_hashes(X: np.ndarray) -> list[str]:
    """Kratki hash sadržaja svake epohe, za otkrivanje točnih duplikata signala."""
    return [hashlib.md5(np.ascontiguousarray(X[i]).tobytes()).hexdigest()[:16] for i in range(len(X))]


def draw_margins(record_ids, seed: int = sio.RANDOM_STATE,
                 low_min: float = MARGIN_RANGE_MIN[0], high_min: float = MARGIN_RANGE_MIN[1]) -> pd.DataFrame:
    """Nasumične margine wakea po snimci: zasebno za početak i kraj, cijeli broj
    epoha, jednoliko u ``[low_min, high_min]`` minuta.

    Izvlačenje je deterministično: generator ovisi samo o ``seed`` i imenu
    snimke, pa isti seed uvijek daje iste margine, neovisno o redoslijedu snimki
    i o tome koje su snimke u skupu.
    """
    lo = int(round(low_min * 60 / sio.EPOCH_SEC))
    hi = int(round(high_min * 60 / sio.EPOCH_SEC))
    rows = []
    for rid in record_ids:
        rng = np.random.default_rng([seed, zlib.crc32(str(rid).encode())])
        rows.append({"record_id": rid, "margin_start": int(rng.integers(lo, hi + 1)),
                     "margin_end": int(rng.integers(lo, hi + 1))})
    out = pd.DataFrame(rows)
    out["margin_start_min"] = out.margin_start * sio.EPOCH_SEC / 60
    out["margin_end_min"] = out.margin_end * sio.EPOCH_SEC / 60
    return out


def add_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaje stupac ``segment``: oznaka neprekinutog niza epoha (susjedne
    ``epoch_idx`` iste snimke). Redovi se sortiraju po (snimka, epoha)."""
    out = df.sort_values(["record_id", "epoch_idx"], kind="stable").reset_index(drop=True)
    new = (out.record_id != out.record_id.shift()) | (out.epoch_idx.diff() != 1)
    out["segment"] = new.cumsum() - 1
    return out


def select_epochs(index: pd.DataFrame, margins: pd.DataFrame) -> pd.DataFrame:
    """Zadržava epohe unutar nasumičnih margina i dodaje ``segment``.

    Epoha je unutar margine ako je od razdoblja sna udaljena najviše
    ``margin_start`` epoha prije prve epohe sna i ``margin_end`` epoha poslije
    zadnje. Epohe unutar razdoblja sna (uključujući W usred noći) uvijek ostaju.
    """
    m = margins.set_index("record_id")
    start = index.record_id.map(m.margin_start)
    end = index.record_id.map(m.margin_end)
    if start.isna().any():
        raise KeyError("margine nisu izvučene za sve snimke u indeksu")
    inside = (index.before_onset <= start) & (index.after_offset <= end)
    return add_segments(index[inside])


def context_positions(df: pd.DataFrame, before: int, after: int) -> dict[int, np.ndarray]:
    """Za svaki redak i pomak ``o`` u ``[-before, after]`` vraća položaj retka
    susjedne epohe (``epoch_idx + o``) **unutar istog segmenta**.

    ``df`` mora biti rezultat ``add_segments`` (sortiran po snimci i epohi).
    Ako susjed ne postoji (rub segmenta, rupa ili rub snimke), koristi se
    najbliža dostupna epoha prema središtu (rubna replikacija; za pomak 0 je to
    sama epoha). Epohe s indeksima 10 i 12 uz izbačenu 11 nikad nisu susjedi.
    """
    seg = df.segment.to_numpy()
    n = len(df)
    if n and not (np.diff(seg) >= 0).all():
        raise ValueError("df mora biti sortiran i imati rastuće oznake segmenta (pp.add_segments)")
    base = np.arange(n)
    pos = {0: base}
    for step in (1, -1):
        for o in range(1, (after if step == 1 else before) + 1):
            cand = base + step * o
            inside = (cand >= 0) & (cand < n)
            ok = inside & (seg[np.clip(cand, 0, n - 1)] == seg)
            pos[step * o] = np.where(ok, cand, pos[step * (o - 1)])
    return pos


def stack_context(features: np.ndarray | pd.DataFrame, df: pd.DataFrame, before: int, after: int,
                  names: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Slaže značajke epoha ``t-before … t+after`` u jedan redak (stacking).

    Susjedi su samo epohe iz istog segmenta (``context_positions``). Oznake
    susjeda se ne koriste, samo njihove značajke. ``after > 0`` koristi buduće
    epohe, pa je to naknadna analiza snimke, a ne klasifikacija u stvarnom vremenu.
    ``features`` mora biti poravnat s ``df`` redak po redak.
    """
    F = features.to_numpy() if isinstance(features, pd.DataFrame) else np.asarray(features)
    if names is None:
        names = list(features.columns) if isinstance(features, pd.DataFrame) else [f"f{i}" for i in range(F.shape[1])]
    if len(F) != len(df):
        raise ValueError("features i df moraju imati isti broj redaka")
    pos = context_positions(df, before, after)
    offsets = range(-before, after + 1)
    X = np.hstack([F[pos[o]] for o in offsets])
    cols = [f"{c}__t{o:+d}" for o in offsets for c in names]
    return X, cols


def transition_matrix(df: pd.DataFrame, n_classes: int = len(sio.STAGE_ORDER)) -> pd.DataFrame:
    """Matrica prijelaza P(sljedeća faza | trenutna faza) iz susjednih epoha
    unutar istog segmenta (zahtijeva stupac ``segment``, vidi ``add_segments``).

    Za modeliranje se mora računati samo na trening ispitanicima.
    """
    nxt = df.segment.shift(-1) == df.segment
    a = df.label.to_numpy()[nxt.to_numpy()]
    b = df.label.shift(-1).to_numpy()[nxt.to_numpy()].astype(int)
    counts = np.zeros((n_classes, n_classes))
    np.add.at(counts, (a, b), 1)
    totals = counts.sum(axis=1, keepdims=True)
    P = np.divide(counts, totals, out=np.full_like(counts, np.nan), where=totals > 0)
    return pd.DataFrame(P, index=sio.STAGE_ORDER, columns=sio.STAGE_ORDER)


def fit_amplitude_thresholds(index: pd.DataFrame, k: float = 3.0) -> dict[str, float]:
    """Gornja granica raspona amplitude (µV) po kanalu: Tukeyeva ograda
    Q3 + k * IQR na log10(ptp). Log-skala jer je raspodjela ptp jako asimetrična.

    Pravilo koristi samo signal (ne oznake faza) i isto je za sve faze, pa ne
    briše selektivno epohe pojedine klase.
    """
    thr = {}
    for col in [c for c in index.columns if c.startswith("ptp_")]:
        v = np.log10(index[col].clip(lower=1e-3))
        q1, q3 = v.quantile([0.25, 0.75])
        thr[col] = float(10 ** (q3 + k * (q3 - q1)))
    return thr


def flag_artifacts(index: pd.DataFrame, thresholds: dict[str, float],
                   flat_frac: float = 0.5, min_std_uv: float = 1.0) -> pd.DataFrame:
    """Dodaje stupce ``art_amp``, ``art_flat``, ``art_nan``, ``artifact`` i ``keep``.

    art_amp  : raspon amplitude iznad granice u bilo kojem kanalu
    art_flat : u bilo kojem kanalu više od ``flat_frac`` uzoraka bez promjene
               ili std < ``min_std_uv`` (odspojena elektroda / ravan signal)
    art_nan  : epoha sadrži NaN
    """
    out = index.copy()
    chans = sorted({c.split("_")[1] for c in thresholds})
    out["art_amp"] = np.any([out[f"ptp_{c}"] > thresholds[f"ptp_{c}"] for c in chans], axis=0)
    out["art_flat"] = np.any([(out[f"flat_{c}"] > flat_frac) | (out[f"std_{c}"] < min_std_uv) for c in chans], axis=0)
    out["art_nan"] = out["n_nan"] > 0
    out["artifact"] = out[["art_amp", "art_flat", "art_nan"]].any(axis=1)
    out["keep"] = ~out["artifact"]
    return out


def record_index(row) -> tuple[pd.DataFrame, dict]:
    """Indeks epoha jedne snimke + statistika izbačenih epoha."""
    d = sio.load_epochs(row.psg_path, row.hyp_path, band=FILTER_BAND,
                        trim_margin_min=MAX_MARGIN_MIN, drop_unknown=True)
    labels = sio.epoch_labels(row.hyp_path, row.duration_s, row.hyp_offset_s)
    start, stop = sio.trim_wake(labels, MAX_MARGIN_MIN)
    sleep = np.flatnonzero(labels >= 1)
    first_sleep, last_sleep = (int(sleep[0]), int(sleep[-1])) if sleep.size else (0, 0)
    stats = {
        "record_id": row.record_id,
        "n_total": len(labels),
        "n_outside_trim": len(labels) - (stop - start),
        "n_unknown_in_trim": int((labels[start:stop] == sio.UNKNOWN).sum()),
        "n_kept_before_artifacts": len(d["y"]),
        "first_sleep_idx": first_sleep,
        "last_sleep_idx": last_sleep,
    }
    if len(d["y"]) == 0:
        return pd.DataFrame(), stats
    q = epoch_quality(d["X"])
    idx = pd.DataFrame({
        "record_id": row.record_id,
        "subject_key": row.subject_key,
        "cohort": row.cohort,
        "night": row.night,
        "condition": row.condition,
        "epoch_idx": d["epoch_idx"],
        "label": d["y"].astype(int),
        # udaljenost od razdoblja sna u epohama (0 = unutar razdoblja od prve do zadnje epohe sna)
        "before_onset": np.maximum(0, first_sleep - d["epoch_idx"]),
        "after_offset": np.maximum(0, d["epoch_idx"] - last_sleep),
    })
    idx["stage"] = idx["label"].map(sio.STAGE_NAMES)
    idx["hash"] = epoch_hashes(d["X"])
    return pd.concat([idx, q], axis=1), stats


def build_epoch_index(records: pd.DataFrame, cache_path: Path | None = None,
                      progress: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Indeks svih epoha (sa svih snimki) + tablica izbačenih epoha po snimci."""
    stats_path = None
    if cache_path is not None:
        cache_path = Path(cache_path)
        stats_path = cache_path.with_name(cache_path.stem.replace(".csv", "") + "_stats.csv")
        if cache_path.exists() and stats_path.exists():
            return pd.read_csv(cache_path, dtype={"hash": str}), pd.read_csv(stats_path)
    it = records.itertuples()
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, total=len(records))
    parts, stats = [], []
    for row in it:
        idx, st = record_index(row)
        parts.append(idx)
        stats.append(st)
    index = pd.concat(parts, ignore_index=True)
    stats = pd.DataFrame(stats)
    if cache_path is not None:
        index.to_csv(cache_path, index=False)
        stats.to_csv(stats_path, index=False)
    return index, stats
