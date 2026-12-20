# Plan projekta (revidirana verzija): klasifikacija faza spavanja (Sleep-EDF)

Odabrani smjer: **klasifikacija pet faza spavanja iz EEG-a (Random Forest, SVM, XGBoost) uz vremenski model (kontekst
susjednih epoha i HMM) plus eksperiment generalizacije SC → ST.**

## Status

| Faza | Stanje | Izlaz |
|---|---|---|
| 1. Definicija problema i EDA | gotovo (dodane sekcije 1.6–1.8, dob na razini ispitanika) | `notebooks/01_eda.ipynb`, `figures/01–08`, `16–18` |
| 2. Predobrada | gotovo | `notebooks/02_preprocessing.ipynb`, `features/epoch_index*.csv` |
| 3. Značajke | sljedeće | `features/features.csv` |
| 4. Modeli i tuning | | |
| 5. Evaluacija | | |
| 6. Interpretacija | | |

## Što se promijenilo u odnosu na prvi plan

| # | Promjena | Razlog |
|---|---|---|
| 1 | **Varijabilno skraćivanje W:** nasumična margina 10 do 40 min po snimci, zasebno za početak i kraj, fiksni seed (umjesto fiksnih 30 min) | prijedlog profesora; fiksna margina daje vremenskom modelu pokazatelj položaja u snimci |
| 2 | **Vremenski model** postaje dio plana, etapno: kontekstne značajke → HMM izglađivanje → (opcionalno) rekurentna mreža | prijedlog profesora |
| 3 | **Indeks epoha umjesto spremanja epoha:** signali se ne spremaju, spremaju se oznake, mjere kvalitete i položaj u snimci | signali bi imali oko 2,4 GB; svi rade na istom skupu |
| 4 | **Nadskup od 40 min + margina kao filter:** značajke se računaju jednom, margina se mijenja bez ponovnog čitanja EDF-a | najsporiji korak (ekstrakcija) ostaje jednokratan |
| 5 | **Segmenti:** oznaka neprekinutog niza epoha | susjedi i prijelazi smiju se uzimati samo unutar segmenta |
| 6 | **Fiksno kodiranje klasa** (W=0, N1=1, N2=2, N3=3, REM=4) umjesto `LabelEncoder` | `LabelEncoder` bi sortirao abecedno (W bi dobio 4); preslikavanje je inače isto |
| 7 | **Artefakti:** pravila izvedena iz podataka (Tukeyeva ograda na log rasponu amplitude, ravan signal, NaN) | zahtjev: zaključci iz podataka, ne iz literature |
| 8 | **Balansiranje: 5 varijanti** (`none`, `class_weight`, `random_over`, `random_under`, `smote`) | `random_over` i `random_under` različito utječu na veličinu skupa |
| 9 | **Istraživačka pitanja** RQ1–RQ7 s mjestom odgovora, uz prijedlog RQ8 (vremenski kontekst) | |
| 10 | **Ispravak EDA:** korelacije s dobi računaju se na razini ispitanika (n = 78 SC), ne snimki (n = 153) | dvije noći istog ispitanika nisu nezavisne (pseudoreplikacija) |
| 11 | **Dodatni EDA (1.6–1.8):** matrice prijelaza (SC/ST, placebo/temazepam), trajanja nizova, hipnogrami cijele noći | prijedlog profesora; prijelazi su ulaz HMM-a |
| 12 | **Dodatni eksperimenti** (popis niže): filtri, normalizacija, grupe značajki, kanali, kontekst 1/3/5/9, usporedba podjela | prijedlog profesora, odabrane jednostavne varijante |
| 13 | **RQ9–RQ11** i dodatne metrike (Kappa, ROC-AUC OvR, raspodjela po ispitaniku) | prijedlog profesora |

## Što profesor točno traži (nepromijenjeno)

- Svaka od 6 faza ima **kod, tekstualno obrazloženje i vizualizacije**.
- Najmanje **2 modela** s različitim hiperparametrima i **Grid ili Random Search**.
- **Baseline** i **ablation study** (što je svaki korak dodao rezultatu).
- **Bez curenja podataka:** testni skup se ne koristi za optimizaciju, a epohe istog ispitanika ne smiju završiti i u
  treningu i u testu.
- Reproducibilnost (fiksni `random_state`, `requirements.txt`, redoslijed izvođenja) i pregledan kod.
- Sve odluke obrazložiti i interpretirati. Nije potrebno koristiti sve navedene metode.

## Istraživačka pitanja

| | Pitanje | Faza |
|---|---|---|
| RQ1 | Koje EEG značajke najbolje razlikuju faze spavanja i najviše doprinose klasifikaciji? | 3, 6 |
| RQ2 | Koji model (RF, SVM, XGBoost) najbolje klasificira pet faza na neviđenim ispitanicima iz SC skupa? | 4, 5 |
| RQ3 | Kako neuravnoteženost, balansiranje i PCA utječu na rezultate, osobito za N1? | 2, 5 |
| RQ4 | Koje se faze najčešće miješaju i zašto? | 5, 6 |
| RQ5 | Generaliziraju li modeli istrenirani na SC na ST i koje faze najviše doprinose padu? | 5 (Exp. 2) |
| RQ6 | Razlikuje li se uspješnost na placebo i temazepam noćima? | 5 (Exp. 2) |
| RQ7 | Može li prilagodba predobrade (npr. relativna snaga pojaseva) smanjiti razliku između SC i ST? | 5 (Exp. 3) |
| RQ8 *(prijedlog)* | Koliko vremenski kontekst (susjedne epohe, HMM) poboljšava klasifikaciju i smanjuje zablude, osobito N1↔W? | 4, 5, 6 |
| RQ9 *(prijedlog)* | Je li jedan EEG kanal dovoljan (Fpz-Cz, Pz-Oz ili oba)? | 3, 5 |
| RQ10 *(prijedlog)* | Koliko je procjena optimističnija pri podjeli po epohama i po snimkama nego po ispitanicima? | 5 |
| RQ11 *(prijedlog)* | Mijenja li izbor filtra predobrade rezultat? | 2, 5 (pojednostavljeno) |

## Faza 1: definicija problema i EDA (gotovo)

Opis podataka (197 snimki, 153 SC, 44 ST), definicija problema, EDA grafovi, rizici (neuravnoteženost, ovisnost uzoraka,
curenje). Bilježnica: `notebooks/01_eda.ipynb`.

Dodano nakon komentara profesora: 1.6 matrice prijelaza (SC, ST, placebo, temazepam; testovi na vjerojatnosti
ostanka u fazi, Bonferroni), 1.7 trajanja nizova iste faze, 1.8 hipnogrami cijele noći (SC najmlađi/najstariji,
ST placebo naspram temazepama). Korelacije s dobi su ispravljene na razinu ispitanika.

Napomena: EDA je rađena s fiksnih 30 min margine. Konačni skup koristi nasumičnu marginu (Faza 2), pa se brojke
za W u Fazi 1 i Fazi 2 malo razlikuju.

## Faza 2: predobrada (gotovo)

- Učitavanje EDF-a (MNE), samo EEG Fpz-Cz i Pz-Oz, poravnanje s hipnogramom, filtar 0,3–35 Hz.
- Faze 3 i 4 → **N3**. `?`, `Movement time` i epohe bez oznake se izbacuju i dokumentiraju.
- **Varijabilno skraćivanje W** (`pp.draw_margins`, `pp.select_epochs`): nadskup 40 min, margina 10–40 min po
  snimci, zasebno za početak i kraj, seed 42.
- **Artefakti** (`pp.flag_artifacts`), duplikati, nedostajuće vrijednosti, kodiranje klasa.
- **Segmenti** (`pp.add_segments`) i matrica prijelaza (`pp.transition_matrix`).
- **Pipeline** (`src/pipelines.py`): `StandardScaler` → [PCA] → [uzorkovanje] → model, sve unutar `imblearn` Pipelinea.

Izlazi u `features/` (nije u gitu, regenerira se pokretanjem bilježnice):

| Datoteka | Sadržaj |
|---|---|
| `epoch_index_superset.csv` | sve epohe nadskupa bez artefakata, s `before_onset` / `after_offset` (**za ekstrakciju značajki**) |
| `margins_seed42.csv` | margine po snimci |
| `epoch_index.csv` | konačni skup (seed 42) s oznakom `segment` |

## Faza 3: inženjerstvo značajki

- Ekstrakcija na **epohama iz `epoch_index_superset.csv`** (jednom), po epohi i kanalu:
  - statističke (mean, std, min/max, RMS, skewness, kurtosis),
  - snaga pojaseva (delta, theta, alfa, sigma, beta; Welch), apsolutna i relativna,
  - omjeri pojaseva, spektralna entropija, Hjorthovi parametri.
- Spremanje: `features/features.csv`, ključ `(record_id, epoch_idx)`.
- **Zabranjeni ulazi modela:** `epoch_idx`, `before_onset`, `after_offset` i bilo što što otkriva položaj u snimci
  (vrijeme od početka, redni broj epohe). Inače model uči položaj, a ne fazu.
- **Kontekstne značajke:** za epohu `t` značajke epoha `t±1…t±k` **iz istog segmenta**. Kad susjeda nema (rub segmenta),
  vrijednost je nedostajuća i tretira se isto za sve modele (ispuna ili indikator). `k` je hiperparametar.
- **Grupe značajki (ablacija):** vremenske / frekvencijske / nelinearne (spektralna entropija, permutacijska entropija,
  Petrosian FD; bez sample entropy zbog cijene). Isti model, dodavanje grupa redom.
- **Normalizacija (varijante):** apsolutna, relativna snaga pojaseva, po snimci (medijan/IQR na epohama nadskupa).
  Napomena: normalizacija po snimci je offline (koristi cijelu noć), ograničenje za stvarno vrijeme.
- **Kanali:** Fpz-Cz, Pz-Oz, oba (RQ9). **Višeskalno** (30 s + usrednjavanje 2–3 epohe): opcionalno.
- **Usporedba filtara (RQ11, pojednostavljeno):** 4 konfiguracije na istom skupu epoha, jednostavne značajke, fiksni RF.
- Odabir značajki: uklanjanje jako korelativnih, važnost iz RF-a. PCA kao zasebna varijanta (sa i bez).
- Korelacijska matrica značajki (rezervirano mjesto iz bilježnice 1).
- Sve što se uklapa na podacima (odabir značajki po važnosti, PCA) radi se **unutar foldova**.

## Faza 4: modeliranje

**4a. Modeli po epohi**
- **Baseline:** `DummyClassifier` (većinska klasa) i logistička regresija. (LightGBM se ne uvodi.)
- **Glavni modeli:** Random Forest, SVM, XGBoost (dva su minimum).
- **Balansiranje:** `none`, `class_weight`, `random_over`, `smote` u glavnoj usporedbi; `random_under` u dodatku.
- Hiperparametri: RF (`n_estimators`, `max_depth`, `min_samples_split`, `max_features`), SVM (`C`, `kernel`, `gamma`),
  XGBoost (`learning_rate`, `n_estimators`, `max_depth`, `subsample`).
- Tuning: Random Search (grubo), Grid Search (fino), `GroupKFold` po ispitaniku. RF i XGBoost su ansambli (bagging,
  boosting).
- SVM s RBF jezgrom je presporo na punom skupu: trening na **podskupu ispitanika** (ne epoha) ili `LinearSVC`.
- XGBoost + `class_weight`: koristi se `BalancedSampleWeight` (`adapt_grid` prilagođava imena hiperparametara).

**4b. Vremenski model (novo)**
1. **Kontekstne značajke** (Faza 3, `pp.stack_context`, testirano) s istim modelima. Cilj: izmjeriti dobit konteksta.
   Veličine: 1, 3, 5, 9 epoha (simetrično) i varijanta **samo prošle epohe, k = 5** (bez budućih). Rub segmenta:
   replikacija najbliže epohe unutar segmenta. Za kontekst i HMM balansiranje samo `class_weight`.
2. **HMM izglađivanje (hibridni HMM):**
   - klasifikator daje vjerojatnosti `P(faza | značajke)` po epohi,
   - emisija = vjerojatnost podijeljena s priorom klase (skalirana vjerodostojnost),
   - **matrica prijelaza i prior uče se samo na trening ispitanicima** (`pp.transition_matrix`),
   - Viterbi dekodiranje **zasebno za svaki segment**,
   - parametri izglađivanja (npr. težina prijelaza) biraju se na **izvan-foldnim (out-of-fold) predviđanjima**
     unutar trening dijela, jer su predviđanja modela na vlastitim trening podacima preoptimistična.
3. *(opcionalno, ako ostane vremena)* BiGRU nad nizom značajki. Zahtijeva torch i nizove po segmentima.

## Faza 5: evaluacija

- Podjela **na razini ispitanika:** `GroupShuffleSplit` za hold-out skup ispitanika koji se do kraja ne dira,
  `GroupKFold` ili `StratifiedGroupKFold` za CV i tuning. Grupa = `subject_key` (obje noći istog ispitanika zajedno).
- Metrike: Accuracy, Balanced Accuracy, Precision/Recall/F1 po klasi, **Macro F1** kao glavna, uz Cohenov Kappa,
  ROC-AUC (OvR) i raspodjelu Macro F1 **po ispitaniku** (boxplot), ne samo prosjek.
- **Usporedba podjela (RQ10):** po epohama, po snimkama, po ispitanicima; podjele se spremaju u `features/splits.csv`
  (`subject_key`, `record_id`, `fold`) da svi koriste iste.
- **Analiza grešaka:** confusion matrice, po ispitaniku, po dobi; **predviđeni naspram pravog hipnograma** za nekoliko
  ispitanika (najbolji, medijan, najgori).
- Vizualizacije: confusion matrice, learning curves (po ispitanicima), usporedba balansiranja, prije i poslije PCA.
- **Ablacijska tablica:** baseline → + značajke → + balansiranje → + PCA/selekcija → + tuning → **+ kontekst → + HMM**.
- **Osjetljivost na marginu:** isti pokus s 5 različitih seedova margine, izvještaj prosjeka ± SD Macro F1.
- **Dokaz curenja (RQ3/rizici):** usporedba nasumične podjele epoha i podjele po ispitaniku, kako bi se izmjerilo
  koliko je prva optimističnija.
- **Opcionalno, generalizacija (RQ5–RQ7):**
  - Exp. 1: SC unutar skupa (gore).
  - Exp. 2: model treniran na SC, test na ST bez ponovnog treniranja, ST odvojen na placebo i temazepam.
    Za HMM: prijelazi iz SC primjenjuju se na ST (pretpostavka koju treba provjeriti usporedbom matrica prijelaza).
  - Exp. 3: relativna snaga umjesto apsolutne, standardizacija po snimci.
- U tekst napisati sve mjere protiv curenja.

## Faza 6: interpretacija i zaključak

- Feature importance (RF) i **SHAP**.
- Analiza grešaka: zašto se miješaju N1↔W, N2↔N3, N1↔REM; **što je kontekst/HMM ispravio, a što ne** (RQ8).
- Odgovori na istraživačka pitanja redom.
- Ablacijska tablica kao središnji rezultat.
- Ograničenja (jedan EEG par kanala, dob, ST populacija, temazepam, kratki segmenti oko artefakata) i budući rad
  (duboko učenje na sirovom signalu).

## Pravila za interpretaciju (dogovor)

Svi zaključci u tekstu temelje se na brojkama izračunatim na našim podacima, a ne na literaturi. Hipoteze su dopuštene
samo ako su označene kao hipoteze koje se testiraju u kasnijoj fazi. Svaka brojka u tekstu ima ćeliju koja ju proizvodi.

## Podjela posla (prijedlog)

| Osoba | Zadaci |
|---|---|
| **A** | Faza 1, Faza 2 (gotovo), pipeline za balansiranje, HMM izglađivanje (Faza 4b) |
| **B** | Faza 3 (značajke, kontekst, selekcija, PCA), Faza 4a (modeli i tuning) |
| **Zajedno** | Točka spajanja (`features/features.csv`), Faza 5, Faza 6, README, uređivanje bilježnice |

Presudna točka spajanja je `features/features.csv` s ključem `(record_id, epoch_idx)` i pridruženim stupcima iz
`epoch_index_superset.csv`.

## Redoslijed rada

1. ~~Podaci, EDA, indeks epoha, pipeline~~ (gotovo).
2. Ekstrakcija značajki na nadskupu (najsporiji korak, pokrenuti rano).
3. Baseline i modeli po epohi, balansiranje, PCA, tuning, ablacija (4a).
4. Evaluacija na hold-outu (5), zatim kontekstne značajke i HMM (4b), ablacija proširena.
5. Eksperimenti SC → ST ako ima vremena (5, opcionalno).
6. SHAP, analiza grešaka, zaključak, čišćenje koda.

## Ako ponestane vremena (red odricanja, od prvog)

1. Rekurentna mreža (4b, točka 3).
2. Exp. 3 (relativna snaga) i SVM tuning na punom skupu.
3. Seedovi margine: smanjiti s 5 na 3.
4. Exp. 2 ostaviti, jer odgovara na RQ5 i RQ6.

Ne odriče se: podjela po ispitaniku, baseline, ablacija, balansiranje, HMM izglađivanje (rezultat je jeftin kad
klasifikator postoji).

## Nepoznanice

- **Rok i format predaje** (bilježnica, izvještaj, prezentacija) nisu poznati.
- **Što profesor misli pod "vremenskim modelom":** pretpostavljeno kontekst + HMM. Ako misli na LSTM/GRU, 4b točka 3
  postaje obavezna i traži znatno više vremena.
- **Primjenjuje li se nasumična margina i na testne ispitanike:** pretpostavljeno da (isti seed), radi usporedivosti.
