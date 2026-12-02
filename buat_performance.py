"""Buat model_cbir/performance.json dari CSV hasil notebook (tanpa menjalankan ulang notebook).

Pakai:   python buat_performance.py                       (cari otomatis)
         python buat_performance.py <folder_csv> <folder_model>
<folder_csv>   = folder keluaran notebook (berisi ringkasan_metrik_peringkat.csv, dst.), biasanya notebook/cbir_topeng_output
<folder_model> = folder model_cbir (berisi meta.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).parent


def pick(arg, cands, need):
    for p in ([Path(arg)] if arg else []) + [here / c for c in cands]:
        if (p / need).exists():
            return p
    sys.exit(f"Folder dengan '{need}' tidak ditemukan. Beri path-nya sebagai argumen.")


csv_dir = pick(sys.argv[1] if len(sys.argv) > 1 else None, ["notebook/cbir_topeng_output", "cbir_topeng_output"], "ringkasan_metrik_peringkat.csv")
model_dir = pick(sys.argv[2] if len(sys.argv) > 2 else None, ["notebook/model_cbir", "model_cbir"], "meta.json")
meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
rd = lambda n: pd.read_csv(csv_dir / n)
f = lambda x: None if x is None or pd.isna(x) else float(x)

R = rd("ringkasan_metrik_peringkat.csv")
R = R[R["Subset"] == "semua kueri uji"]
S1, S2, S2B = "s1_resize_saja", "s2_praproses_penuh", "s2b_praproses_otomatis"


def pm(scen, prefix):
    r = R[(R["Skenario"] == scen) & R["Model"].str.startswith(prefix)]
    return None if r.empty else {"P@10": f(r.iloc[0]["P@10"]), "mAP": f(r.iloc[0]["mAP_strict"]), "P@5": f(r.iloc[0]["P@5"])}


scens = [s for s in (S1, S2, S2B) if s in set(R["Skenario"])]
abl_sc = S2B if S2B in scens else S2
pc = rd("hasil_per_kelas.csv")
fb, ct = rd("hasil_relevance_feedback.csv"), rd("hasil_relevance_feedback_kontrol.csv")
fb, ct = fb.sort_values("Putaran"), ct.sort_values("Putaran")
rs = rd("ringkasan_relevance_feedback.csv")
rrow = (rs[rs["Kueri"].str.contains("2b")] if rs["Kueri"].str.contains("2b").any() else rs).iloc[0]
rob_file = "hasil_ketahanan_citra_mentah.csv" if (csv_dir / "hasil_ketahanan_citra_mentah.csv").exists() else "hasil_ketahanan.csv"
K = rd(rob_file)
cases = list(dict.fromkeys(K["Perturbasi"]))
rv = lambda prefix: [f(K[(K["Perturbasi"] == c) & K["Model"].str.startswith(prefix)].iloc[0]["mAP_strict"]) for c in cases]
rand = R[(R["Skenario"] == abl_sc) & R["Model"].str.startswith("Acak")].iloc[0]
A = rd("ablasi_fitur_uji.csv")
A = A[A["Skenario"] == abl_sc]
B = rd("uji_bootstrap_selisih.csv")
B = B[(B["Skenario"] == abl_sc) & (B["Metrik"] == "mAP ketat")]


def claim(text, a, b):
    r = B[B["A"].str.startswith(a) & B["B"].str.startswith(b)]
    if r.empty:
        return None
    r = r.iloc[0]
    return {"text": text, "diff": f(r["Selisih (poin)"]), "lo": f(r["CI95 bawah"]), "hi": f(r["CI95 atas"]), "ok": bool(r["CI95 bawah"] > 0)}


claims = [claim("Model 1 lebih baik dari baseline (bobot sama)", "Model 1:", "Baseline SIFT"),
          claim("Model 1 lebih baik dari baseline dengan bobot dituning", "Model 1:", "Baseline [16] dengan bobot"),
          claim("Warna menambah dibanding HOG saja", "Model 1:", "HOG saja (cosine)")]
claims = [c for c in claims if c]
claims.append({"text": "Umpan balik lebih baik dari kontrol", "diff": f(rrow["Selisih mAP (RF - kontrol)"]), "lo": f(rrow["CI95 bawah"]),
               "hi": f(rrow["CI95 atas"]), "ok": bool(rrow["CI95 bawah"] > 0)})
c = claim("Tekstur (LBP) menambah ketepatan: Model 2 dibanding Model 1", "Model 2:", "Model 1:")
if c:
    claims.append(c)

P = {"n_queries": int(pc["Jumlah kueri"].sum()), "min_weight_block": float(meta.get("min_weight_block", 0.0)),
     "feedback_rounds": int(fb["Putaran"].max()),
     "random": {"P@10": f(rand["P@10"]), "mAP": f(rand["mAP_strict"])},
     "scenarios": {s: {"baseline": pm(s, "Baseline SIFT"), "baseline_tuned": pm(s, "Baseline [16] dengan bobot"), "model1": pm(s, "Model 1:"),
                       "model2": pm(s, "Model 2:"), "model2_free": pm(s, "Model 2b"),
                       "weights": {k: v for k, v in meta["scenarios"].get(s, {}).get("weights", {}).items() if k in ("w1", "w2")}} for s in scens},
     "ablation_scenario": abl_sc,
     "ablation": [{"name": r["Konfigurasi"], "mAP": f(r["mAP_strict"])} for _, r in A.iterrows()],
     "per_class": [{"label": r["label"], "model2": f(r["P@10 Model 2"]), "baseline": f(r["P@10 Baseline"])} for _, r in pc.iterrows()],
     "feedback": {"rounds": [int(x) for x in fb["Putaran"]], "rf_mAP": [f(x) for x in fb["mAP_strict"]], "control_mAP": [f(x) for x in ct["mAP_strict"]]},
     "feedback_diff": {"diff": f(rrow["Selisih mAP (RF - kontrol)"]), "lo": f(rrow["CI95 bawah"]), "hi": f(rrow["CI95 atas"]), "scope": str(rrow["Kueri"])},
     "robust": {"scenario": "s2b_praproses_otomatis (citra mentah)" if "mentah" in rob_file else "s2_praproses_penuh",
                "cases": cases, "baseline": rv("Baseline SIFT"), "model1": rv("Model 1:"), "model2": rv("Model 2:")},
     "claims": claims}
out = model_dir / "performance.json"
out.write_text(json.dumps(P, indent=2, ensure_ascii=False), encoding="utf-8")
print("Tersimpan:", out)
print("Bobot minimum di model:", P["min_weight_block"], "| skenario:", scens)
