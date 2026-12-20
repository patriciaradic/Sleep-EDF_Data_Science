# Sleep-EDF Data Science

Klasifikacija pet faza spavanja (W, N1, N2, N3, REM) iz 30-sekundnih EEG epoha (Fpz-Cz, Pz-Oz) modelima Random Forest,
SVM i XGBoost, uz vremenski kontekst (susjedne epohe, HMM) i eksperiment generalizacije SC → ST (placebo / temazepam).
Evaluacija je isključivo na razini ispitanika (bez curenja podataka).

Izvor podataka: https://physionet.org/content/sleep-edfx/1.0.0/

Detaljan plan, istraživačka pitanja (RQ1–RQ11) i redoslijed rada: [PLAN.md](PLAN.md).

## Status

| Faza | Stanje |
|---|---|
| 1. Definicija problema i EDA | gotovo |
| 2. Predobrada | gotovo |
| 3. Značajke | sljedeće |
| 4. Modeli i tuning | |
| 5. Evaluacija | |
| 6. Interpretacija | |

## Struktura

| Putanja | Sadržaj |
|---|---|
| `data/` | sirovi EDF podaci (nije u gitu); `sleep-cassette/` i `sleep-telemetry/` |
| `notebooks/01_eda.ipynb` | Faza 1: opis podataka, EDA, prijelazi među fazama, trajanja nizova, hipnogrami, rizici |
| `notebooks/02_preprocessing.ipynb` | Faza 2: indeks epoha, artefakti, varijabilno skraćivanje W, segmenti, pipeline |
| `src/sleep_io.py` | učitavanje snimki i hipnograma, oznake po epohi, PSD i snaga pojaseva |
| `src/preprocessing.py` | indeks epoha, margine, segmenti, artefakti, matrica prijelaza, kontekstne značajke |
| `src/pipelines.py` | `imblearn` pipeline (scaler → PCA → uzorkovanje → model) i varijante balansiranja |
| `figures/` | slike iz bilježnica |
| `cache/`, `features/` | međurezultati (nisu u gitu, regeneriraju se pokretanjem bilježnica) |

## Pokretanje

Windows PowerShell, iz korijena repozitorija:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name sleepvenv
```

Podatke staviti u `data/`, zatim bilježnice pokrenuti **redom** (`Run All`): `01_eda.ipynb`, pa `02_preprocessing.ipynb`.
Prvo pokretanje je sporije jer čita zaglavlja i računa indeks epoha; rezultati se spremaju u `cache/` i `features/`.

## Ključne odluke

- Faze 3 i 4 spojene u **N3**; `?`, `Movement time` i epohe bez oznake se izbacuju.
- Filtar 0,3–35 Hz, `random_state = 42` svugdje.
- **Varijabilno skraćivanje W:** nasumična margina 10–40 min prije prvog i poslije zadnjeg sna, po snimci, fiksni seed.
- Artefakti se određuju pravilima izvedenima iz podataka (Tukeyeva ograda na log rasponu amplitude, ravan signal, NaN).
- Podjela po `subject_key` (obje noći istog ispitanika zajedno); scaler, PCA i balansiranje samo unutar pipelinea.
- Položaj u snimci (`epoch_idx`, `before_onset`, `after_offset`) nikad nije ulaz modela.
- Zaključci u tekstu temelje se na brojkama izračunatim na ovim podacima; hipoteze su označene kao hipoteze.
