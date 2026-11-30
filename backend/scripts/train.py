"""Pipeline completo del bloque de ML.

1. Carga y valida train/val/test.
2. Baseline: réplica del paper.
3. Ablación: nuestro ensamble con distintas familias de features.
4. Evaluación en test: métricas, IC 95 % (bootstrap) y McNemar contra el baseline.
5. Guarda el modelo final (artifacts/model.joblib) y el reporte (reports/).

Uso:
    python scripts/train.py --data-dir data/dummy --embedder lsa (Para prueba rapida)
    python scripts/train.py --data-dir data/real  --embedder sbert:all-mpnet-base-v2
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plagio.baseline import PaperBaseline  # noqa: E402
from plagio.data import describe, load_all  # noqa: E402
from plagio.evaluation import PAPER_REPORTED, bootstrap_ci, mcnemar, metrics  # noqa: E402
from plagio.features import PairFeaturizer  # noqa: E402
from plagio.models import WeightedEnsemble  # noqa: E402

ABLATION = {
    "Solo TF-IDF": ("tfidf",),
    "Solo embeddings": ("emb",),
    "TF-IDF + embeddings": ("tfidf", "emb"),
    "TF-IDF + embeddings + sintaxis (final)": ("tfidf", "emb", "syntax"),
}
FINAL = "TF-IDF + embeddings + sintaxis (final)"


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/dummy")
    ap.add_argument("--embedder", default="lsa", help="lsa | sbert:<modelo>")
    ap.add_argument("--threshold", default="youden", choices=["youden", "f1"])
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.time()
    splits = load_all(ROOT / args.data_dir)
    print("Datos:\n" + describe(splits))
    tr, va, te = splits["train"], splits["val"], splits["test"]
    y_tr, y_va, y_te = (d["label"].to_numpy() for d in (tr, va, te))

    results: dict[str, dict] = {}
    preds: dict[str, np.ndarray] = {}

    if not args.skip_baseline:
        print("\n[1/3] Baseline del paper")
        base = PaperBaseline(embedder=args.embedder).fit(tr)
        p = base.predict_proba(te)
        preds["Paper (réplica)"] = (p > 0.5).astype(int)
        results["Paper (réplica)"] = metrics(y_te, preds["Paper (réplica)"], p)

    print("\n[2/3] Features")
    feat = PairFeaturizer(embedder=args.embedder).fit(tr)
    F_tr, F_va, F_te = feat.transform_df(tr), feat.transform_df(va), feat.transform_df(te)

    print("\n[3/3] Ensambles (ablación)")
    final_model = None
    for name, fams in ABLATION.items():
        print(f"- {name}")
        ens = WeightedEnsemble(fams, threshold_method=args.threshold).fit(F_tr, y_tr, F_va, y_va)
        p = ens.predict_proba(F_te)
        preds[name] = (p >= ens.threshold).astype(int)
        results[name] = metrics(y_te, preds[name], p)
        results[name]["threshold"] = ens.threshold
        results[name]["brier_sin_calibrar"] = float(np.mean((ens.predict_proba_raw(F_te) - y_te) ** 2))
        if name == FINAL:
            final_model = ens

    # IC y McNemar del modelo final
    f1_ci = bootstrap_ci(y_te, preds[FINAL], n_boot=args.n_boot)
    acc_ci = bootstrap_ci(y_te, preds[FINAL], metric=lambda a, b: float(np.mean(a == b)), n_boot=args.n_boot)
    stats = {"f1_ci95": f1_ci, "accuracy_ci95": acc_ci}
    if "Paper (réplica)" in preds:
        stats["mcnemar_vs_paper"] = mcnemar(y_te, preds[FINAL], preds["Paper (réplica)"])

    # Guardar
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump({"featurizer": feat, "ensemble": final_model, "embedder": args.embedder}, ROOT / "artifacts" / "model.joblib")
    report = {
        "data_dir": args.data_dir,
        "embedder": args.embedder,
        "results_test": results,
        "final_stats": stats,
        "final_weights": final_model.weights,
        "final_family_weights": final_model.family_weights(),
        "paper_reported": PAPER_REPORTED,
        "seconds": round(time.time() - t0, 1),
    }
    (ROOT / "reports" / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # Reporte en markdown
    lines = [
        f"# Resultados en test ({args.data_dir}, embedder={args.embedder})",
        "",
        "| Modelo | Exactitud | Precisión | Recall | F1 | ROC-AUC | Brier |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| Paper (reportado, marathi) | {pct(PAPER_REPORTED['accuracy'])} | {pct(PAPER_REPORTED['precision'])} | "
        f"{pct(PAPER_REPORTED['recall'])} | {pct(PAPER_REPORTED['f1'])} | — | — |",
    ]
    for name, m in results.items():
        lines.append(
            f"| {name} | {pct(m['accuracy'])} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | "
            f"{m['roc_auc']:.3f} | {m['brier']:.3f} |"
        )
    m = results[FINAL]
    lines += [
        "",
        f"**Modelo final:** umbral = {m['threshold']:.3f} (ROC/{args.threshold}); "
        f"Brier sin calibrar = {m['brier_sin_calibrar']:.3f}, calibrado = {m['brier']:.3f}.",
        f"**IC 95 % (bootstrap, {args.n_boot}):** F1 [{pct(f1_ci[0])}, {pct(f1_ci[1])}], "
        f"exactitud [{pct(acc_ci[0])}, {pct(acc_ci[1])}].",
        f"**Matriz de confusión:** VP={m['tp']}, FP={m['fp']}, VN={m['tn']}, FN={m['fn']}.",
        "**Peso por familia:** " + ", ".join(f"{k}={v:.2f}" for k, v in final_model.family_weights().items()) + ".",
    ]
    if "mcnemar_vs_paper" in stats:
        mc = stats["mcnemar_vs_paper"]
        lines.append(
            f"**McNemar vs. réplica del paper:** b={mc['b']}, c={mc['c']}, p = {mc['p_value']:.4g} ({mc['method']})."
        )
    (ROOT / "reports" / "results.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nListo en {report['seconds']} s. Modelo: artifacts/model.joblib")


if __name__ == "__main__":
    main()
