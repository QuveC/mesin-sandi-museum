# PROGRESS — Task 3 "Mesin Sandi Museum" (tim kebersamaan)

Kompetisi: 30 Nov – 2 Des 2026 · maks 3 submit/hari (reset 07:00 WIB) · notebook + `.pt` paling lambat 3 Des.

## Status per 30 Nov 2026, ±23:55 WIB

| Item | Status | Catatan |
|---|---|---|
| v1 (d512 L8, 6 jam Colab T4) | ✅ selesai | `ckpt/kebersamaan_v1/best.pt` (step 28.000, CV subset 0,7249) + `last.pt` (step 40.476) |
| Submission #1 (v1, mode B + TTT20) | ✅ **public LB 0,739** | `submission (1).csv` |
| Analisis log v1 | ✅ | CV mentok ~0,72 sejak step 20k; train loss 0,37→0,27, val loss datar ~0,41 → **overfitting** (tiap mesin ±35 epoch). v2 "lanjut training" dibatalkan |
| Perbaikan inferensi (lokal, holdout) | ✅ | mode A+B + ensemble best+last: **0,720 → 0,765** (lihat tabel) |
| TTT di atas A+B | ❌ tidak membantu | T 0,764 → 0,756 (TR +4) → `ttt_steps=0` |
| Notebook baru (stages + ensemble + A+B + dropout + import bobot) | ✅ smoke test lulus | Colab: `kebersamaan_Task3_Notebook.ipynb`; Kaggle: `..._kaggle_m2.ipynb` / `..._kaggle_m3.ipynb` |
| **Model ke-2 (m2: 12 layer, dropout 0,1, 6,5 jam)** | 🔄 **user mulai run di Kaggle (30 Nov ±23:55)** | notebook `kebersamaan_Task3_Notebook_kaggle_m2.ipynb`, bobot v1 dari dataset Kaggle (`kaggle_upload/kebersamaan_v1_{best,last}.pt`) |
| Colab | ⏸ tidak jalan | bisa dipakai untuk m3 (perlu varian Colab m3) |

## Hasil lokal (holdout mesin 400-599 + TR-sim 400-599, tanpa TTT)
| Setting | T | TR | CV |
|---|---|---|---|
| v1 best, mode B beam 8 | 0,725 | 0,675 | 0,720 |
| v1 best, mode A beam 4 | 0,733 | 0,735 | 0,733 |
| v1 best, A4 + B8 | 0,759 | 0,715 | 0,755 |
| v1 best, A8 + B8 | 0,762 | 0,715 | 0,758 |
| v1 best+last, A4 + B8 | 0,767 | 0,745 | **0,765** ← dipakai |
| v1 best ×4 urutan + last ×2, A+B | 0,772 | 0,720 | 0,767 (2–3× lebih lambat) |
| + TTT 20 step lr 1e-4 (100+100 mesin) | 0,756 vs 0,764 | 0,69 vs 0,65 | 0,750 vs 0,753 → tidak dipakai |

Analisis error (v1 best, mode B): hit@1 0,56 · hit@2 0,71 · hit@4 0,825 · jawaban di beam 0,83 → masalah utama ranking.
Query 1 kata 0,82–0,85; query panjang 0,60–0,76.

## Estimasi LB
- v1 + inferensi baru: ±0,78–0,80 · + m2: ±0,80–0,82 · bila m2 jauh lebih kuat: ±0,83+. Target user ≥ 0,85 (belum terlihat jalannya).

## Langkah berikutnya
1. **Kaggle (berjalan):** cek di View Logs: `imported .../kebersamaan_v1_best.pt`, `stage kebersamaan_v1 already done -> skipped`, `=== STAGE kebersamaan_m2`, `benchmark ...s/step`. User kirim baris benchmark + `EVAL step` m2.
2. Setelah selesai (±9–10 jam): `/kaggle/working/submission.csv` → submit (keputusan user) → catat LB.
3. Opsional: m3 (8 layer + dropout) di Colab paralel → ensemble v1 + m2 + m3 (impor bobot lewat `<exp>_best.pt` / `<exp>_last.pt` di `/kaggle/input` atau `DATA_DIR/imports/`).
4. Final (2–3 Des): notebook `kebersamaan_Task3_Notebook.ipynb` (RUN_MODE='infer' untuk juri) + `kebersamaan_Task3_model.pt` (bundel ensemble).

## Catatan teknis
- Laptop: RAM bebas sering < 1 GB → analisis pakai `analysis/slim.py` (hanya ±4.000 mesin); 1 job GPU sekaligus.
- Inferensi lokal penuh (v1 ensemble A+B) sempat dihentikan sistem karena RAM habis; belum diulang.
- Cache prediksi bertanda md5 bobot → tidak tertukar antar model.

## File penting
- Sumber notebook: `nb_src/kebersamaan_Task3_Notebook.py` (+ varian `_kaggle_m2.py`, `_kaggle_m3.py`; v1 lama: `_v1.py`) → build: `python nb_src/build.py <nama>`
- Analisis: `analysis/` (a1–a7, `dec.py` decoder mode A, `slim.py`)
- Log Colab v1: `logs/notebook_run_colab.log`; hasil: `experiments.md`, `submissions_log.md`

## Update 1 Des 2026 ±13:30 WIB
* Submission #2 (Kaggle m2 run: ensemble v1 best/last + m2 best/last, A+B, beam 8/4): REPORT CV 0.7946 → **public LB 0.80141**.
* Analisis (train): kunci (kata, output-kata-sebelumnya) konsisten 93.9%; counter global (jumlah vokal/huruf mod k) TIDAK
  menjelaskan state (≤0.59). Error model kebanyakan 1–2 huruf "noise" yang bergantung state. Kandidat union berisi jawaban
  91% (v1 best+last) vs hit@2 76% → ranking = headroom terbesar. Agregasi geo/vote: +0.2 saja.
* **Notebook v3** (`kebersamaan_Task3_Notebook_v3.ipynb` di root; sumber `nb_src/kebersamaan_Task3_Notebook.py`, backup v2:
  `nb_src/kebersamaan_Task3_Notebook_v2_backup.py`): stage m3 (d512 L8 do0.1) + m4 (d640 h10 L8 do0.1) dilatih **paralel di
  T4×2** (worker subprocess, kode notebook ter-embed zlib+base64), inferensi ensemble dibagi 2 GPU lalu cache digabung.
  1 GPU → hanya m3. Colab → default melatih m5 (L10). Impor bobot juga dari `.../ckpt/<exp>/{best,last}.pt` (output notebook).
  Smoke test lokal (2 GPU disimulasikan) lulus end-to-end.
* Eksperimen lokal berjalan: `analysis/a8_rescore.py` (re-scoring eksak kandidat × urutan support × model).
* 1 Des ±13:40: re-scoring eksak ❌ (0.766 → 0.740). Bobot mode A 2× dalam campuran A+B ✅ (0.766 → 0.772; 4× → 0.776) → `INFER['wA']=2.0`
  masuk notebook v3 (smoke test 2-GPU ulang lulus). Counter global hanya menjelaskan 1/3000 mesin. Error sisa = noise 1–2 huruf
  yang bergantung konteks (query 1 kata pun 0.85) → plafon realistis jauh di bawah 0.9.
* 1 Des ±14:30: skala ensemble terukur (a9): 1 run 0.77 → 2 run 0.79–0.80 (wA=4: 0.801). last.pt dari run yang sama hanya +0.3.
  Notebook v3 diubah: m3–m6 masing-masing 2,75 jam, 2 putaran paralel (budget 6,6 jam) di Kaggle T4×2; m7–m8 di Colab;
  run baru hanya kontribusi best.pt; INFER wA=4.
* 1 Des ±14:45: analisis konteks tanpa kata pertama: (kata, kata-sebelumnya) hanya 0.40–0.69 konsisten → state bermemori
  panjang; hipotesis rotor (jumlah nilai huruf mod k ≤ 26) gagal. → fokus ensemble.
* **Training lokal RTX 4050** (27k tok/s, ~2,7 jam/model): `analysis/local_train.py <stage>` (tanpa cache encoding, tanpa EDA);
  m9 jalan 14:41, lalu `analysis/local_chain.sh` otomatis m10 → m11 → m12. Bobot: `work/ckpt/kebersamaan_m9..m12/best.pt`
  → user upload ke dataset Kaggle untuk run final. Log: `logs/local_<stage>.out`.
* 1 Des ±15:45 **Temuan kunci**: noise = counter sepanjang kalimat (TR22770: setiap kemunculan ke-5 huruf {o,e} → geser +10
  bukan +4; TR08504: setiap vokal ke-5 → q). Kata sama di posisi ≥1 hanya 37,8% output-nya sama. Model tidak punya posisi
  tingkat kalimat → ditambah fitur `ext` (ipos/opos/lcnt/vcnt/ccnt/rpos), `CipherLM(feats=True)`, kompatibel ckpt lama,
  uji `analysis/test_feats.py` lulus, smoke test lulus. Stage baru: kebersamaan_f1 (A/B vs m9) dan f2–f5.
  A/B lokal: f1 jalan 15:42 (m9 dijeda di step ~6,9k, lanjut otomatis setelah f1). Kurva m9: step 2k 0,305 | 4k 0,404 | 6k 0,476.
* 1 Des ±16:15: A/B awal (EVAL mode B): f1 vs m9 → step 2k 0,322 vs 0,305; 4k 0,376 vs 0,404 (belum konklusif).
  Tambahan `feats=2` = fitur ext + histogram huruf berjalan per kalimat (dihitung di model; counts + cos/sin mod 2..7).
  Jalur fine-tune model polos → model berfitur (embedding fitur nol = fungsi identik; diuji CPU).
  Antrean lokal `analysis/local_chain2.sh`: f1 → eval → v1f (v1 best + feats=2) → v1c (kontrol) → eval (`logs/ab_v1fc.log`) → m9.
* 1 Des ±16:45: v4 dibangun ulang (embedding fitur init nol). Re-ranker: GBM/lambdarank overfit (lebih buruk); logistik +0,6;
  **log(campuran) + 1,0 × cakupan bigram output support = +0,86** (19 menang/9 kalah) → belum dipakai, divalidasi malam ini di
  holdout 600–799 (`analysis/a13_validate.py`, juga uji TTT khusus TR). Bobot anggota ensemble: bobot sama tetap terbaik.
* 1 Des ±16:55: opsi inferensi baru di sumber notebook (untuk run final): `prior_bigram`, `ttt_only='TR'` (bug substring
  'T' in 'TR' ditemukan & diperbaiki oleh tes CPU), `KB_EXCLUDE`, cache top-12 kandidat per query (`*_cands.json`) untuk
  re-ranking offline. Scan counter: aturan "setiap ke-n dari himpunan huruf" hanya ~0,6% mesin substitusi → tidak dikejar.
  Header notebook diperbarui. Folder `UPLOAD_KAGGLE/` siap (notebook v4 + dataset bobot ramping + CARA_PAKAI.txt).
