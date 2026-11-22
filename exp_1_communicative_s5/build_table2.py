"""E10: rebuild Table 2 (tab:h1-gen) under the pre-specified centered rule.

Reads, per model, the run's stored analysis.json (pooled) and analysis_centered.json (centered),
plus optionally that run's WP-B sweeps.json (run_sweeps.py), and emits

  table2_centered.tex  booktabs table in tab:h1-gen's style: centered C1/C2/C3, r_F and z primary;
                       pooled C1/C2/C3 and z alongside; gamma_hat / C2(gamma_hat) when sweeps exist
  table2_centered.md   the same rows for the rebuttal doc, plus k / r_eff / PR / null and the
                       centered z at the other PCA thresholds when sweeps exist

Inputs are explicit. --mapping is a JSON list, one object per model, in table order:
  {"model": "Qwen2.5-32B-Instruct", "params": "32B",
   "pooled": ".../analysis.json", "centered": ".../analysis_centered.json",
   "sweeps": ".../sweeps.json"            (optional),
   "marker": "$^\\dagger$"                (optional, appended to the centered r_F and sig cells)}
Nothing is guessed from directory names (the 72B centered JSON lives apart from its run dir).
--emit_mapping_template ROOT writes a template for the 13 plan §2 runs under ROOT to fill in.

Significance is z > 2 with z = (null_mean - PR) / null_std, the paper's §estimator rule; the stored
pr_significant flag (PR < null_mean - 2 null_std) is cross-checked against it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

PLAN_RUNS = [  # (table name, params, run directory name) -- plan §2, paper row order + 72B
    ("gemma-2-2b-it", "2B", "google_gemma-2-2b-it_10917860"),
    ("Qwen2.5-3B-Instruct", "3B", "Qwen_Qwen2.5-3B-Instruct_10917855"),
    ("gemma-2-9b-it", "9B", "google_gemma-2-9b-it_10917861"),
    ("Qwen2.5-14B-Instruct", "14B", "Qwen_Qwen2.5-14B-Instruct_10917856"),
    ("Ministral-3-8B-Instruct", "8B", "mistralai_Ministral-3-8B-Instruct-2512_10917865"),
    ("Ministral-3-14B-Instruct", "14B", "mistralai_Ministral-3-14B-Instruct-2512_10917868"),
    ("Mistral-Small-24B-Instruct", "24B", "mistralai_Mistral-Small-24B-Instruct-2501_10921577"),
    ("gemma-2-27b-it", "27B", "google_gemma-2-27b-it_10921579"),
    ("Qwen2.5-32B-Instruct", "32B", "Qwen_Qwen2.5-32B-Instruct_10921597"),
    ("Qwen3-32B (reasoning)", "32B", "Qwen_Qwen3-32B_10924665"),
    ("gemma-4-31B-it", "31B", "google_gemma-4-31B-it_10924666"),
    ("Magistral-Small-2506 (reasoning)", "24B", "mistralai_Magistral-Small-2506_10925469"),
    ("Qwen2.5-72B-Instruct", "72B", "Qwen_Qwen2.5-72B-Instruct_10947584"),
]

CHECK, CROSS = r"\checkmark", r"$\times$"


def load(path: Optional[str]) -> Optional[Dict]:
    if not path:
        return None
    with open(os.path.expanduser(os.path.expandvars(path))) as f:  # mapping may use $ARCHIVE / $SCRATCH
        return json.load(f)


def summarize(analysis: Dict, label: str) -> Dict:
    m, ident = analysis["metrics"], analysis["identifiability"]
    z = (m["null_mean"] - m["PR"]) / m["null_std"]
    sig = z > 2
    if bool(m.get("pr_significant", sig)) != sig:
        print(f"WARNING [{label}]: stored pr_significant={m['pr_significant']} disagrees with z>2 (z={z:.4f})",
              file=sys.stderr)
    return dict(
        z=z, sig=sig, PR=m["PR"], null_mean=m["null_mean"], null_std=m["null_std"], k=m["k"],
        r_F=m["frame_dim"], r_F_sig=m.get("frame_dim_significant"), r_F_elbow=m.get("frame_dim_elbow"),
        C=(bool(ident["C1_pass"]), bool(ident["C2_pass"]), bool(ident["C3_pass"])),
        r_eff=ident["r_eff"], n=(ident["n_agree"], ident["n_disagree"], ident["n_resolve"]),
    )


def sweep_extras(sweeps: Optional[Dict]) -> Dict:
    if not sweeps:
        return {}
    out: Dict = {}
    e6 = sweeps.get("e6_gamma") or {}
    if e6:
        out["gamma_hat"] = e6.get("gamma_hat")
        out["C2_gamma"] = e6.get("C2_pass")
        out["n_needed_C2_gamma"] = e6.get("n_needed_C2")
    for r in sweeps.get("rows", []):
        if r["layer"] == "last":
            out[f"z_{r['config']}_{r['threshold']:.2f}"] = r["z"]
            out[f"k_{r['config']}_{r['threshold']:.2f}"] = r["k"]
    return out


def tex_c(c) -> str:
    return "".join(CHECK if x else CROSS for x in c)


def md_c(c) -> str:
    return "/".join("✓" if x else "✗" for x in c)


def fmt(x, nd=2) -> str:
    return "--" if x is None else f"{x:.{nd}f}"


def build_rows(mapping: List[Dict]) -> List[Dict]:
    rows = []
    for ent in mapping:
        pooled, centered = load(ent.get("pooled")), load(ent.get("centered"))
        if pooled is None or centered is None:
            raise SystemExit(f"{ent['model']}: both 'pooled' and 'centered' paths are required")
        rows.append(dict(
            model=ent["model"], params=ent.get("params", ""), marker=ent.get("marker", ""),
            pooled=summarize(pooled, ent["model"] + "/pooled"),
            centered=summarize(centered, ent["model"] + "/centered"),
            extra=sweep_extras(load(ent.get("sweeps"))),
        ))
    return rows


def to_tex(rows: List[Dict]) -> str:
    has_gamma = any("gamma_hat" in r["extra"] for r in rows)
    cols = "lccccc" + "cc" + ("cc" if has_gamma else "")
    head = [r"\textbf{Model}", r"\textbf{Params}", r"\textbf{C1/C2/C3}", r"\textbf{$r_F$}",
            r"\textbf{$z$}", r"\textbf{PR sig.}", r"\textbf{C1/C2/C3}", r"\textbf{$z$}"]
    n_cent, n_pool = 4, 2
    if has_gamma:
        head += [r"\textbf{$\hat\gamma$}", r"\textbf{C2($\hat\gamma$)}"]
    lines = [
        r"\begin{table}[h]",
        r"\caption{H1 across models under the pre-specified within-episode-centered rule. "
        r"Centered columns are primary; pooled C1/C2/C3 and $z$ alongside. C1/C2/C3: "
        r"identifiability conditions on realized agree/disagree/resolve counts at that "
        r"configuration's $r_{\text{eff}}$ (\S\ref{sec:identifiability}). $z=(\overline{\text{PR}}_{\text{null}}"
        r"-\text{PR})/\text{sd}_{\text{null}}$; PR sig.\ is $z>2$. $r_F$: centered frame dimension."
        + (r" $\hat\gamma$: disagreement-conditioned separation margin (App.~\ref{app:profile}); "
           r"C2($\hat\gamma$): C2 with $\hat\gamma$ in the denominator." if has_gamma else "") + "}",
        r"\label{tab:h1-gen}",
        r"\begin{center}",
        r"\small",
        r"\begin{tabular}{" + cols + "}",
        r"\toprule",
        r" & & \multicolumn{" + str(n_cent) + r"}{c}{\textbf{Centered}} & \multicolumn{" + str(n_pool)
        + r"}{c}{\textbf{Pooled}}" + (r" & \multicolumn{2}{c}{\textbf{Centered, E6}}" if has_gamma else "")
        + r" \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}" + (r"\cmidrule(lr){9-10}" if has_gamma else ""),
        " & ".join(head) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        c, p, e = r["centered"], r["pooled"], r["extra"]
        bold = c["sig"] and all(c["C"])
        b = (lambda s: r"\textbf{" + s + "}") if bold else (lambda s: s)
        cells = [
            b(r["model"]), b(r["params"]), tex_c(c["C"]), b(str(c["r_F"]) + r["marker"]),
            b(f"{c['z']:.2f}"), b(("Yes" if c["sig"] else "No") + r["marker"]), tex_c(p["C"]),
            f"{p['z']:.2f}",
        ]
        if has_gamma:
            g = e.get("gamma_hat")
            cells += [fmt(g, 3), "--" if g is None else (CHECK if e.get("C2_gamma") else CROSS)]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    return "\n".join(lines)


def to_md(rows: List[Dict]) -> str:
    thr_cols = []
    for t in ("0.90", "0.99"):
        if any(f"z_centered_{t}" in r["extra"] for r in rows):
            thr_cols.append(t)
    has_gamma = any("gamma_hat" in r["extra"] for r in rows)
    head = ["Model", "Params", "C1/C2/C3 (cent.)", "r_F (cent.)", "z (cent.)", "sig (cent.)",
            "C1/C2/C3 (pooled)", "z (pooled)", "r_F (pooled)", "k / r_eff (cent.)", "n agree/dis/res"]
    head += [f"z cent. @{t}" for t in thr_cols]
    if has_gamma:
        head += ["γ̂", "n_needed C2(γ̂)", "C2(γ̂)"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        c, p, e = r["centered"], r["pooled"], r["extra"]
        cells = [r["model"], r["params"], md_c(c["C"]), str(c["r_F"]), f"{c['z']:.2f}",
                 "Yes" if c["sig"] else "No", md_c(p["C"]), f"{p['z']:.2f}", str(p["r_F"]),
                 f"{c['k']} / {c['r_eff']}", "/".join(str(x) for x in c["n"])]
        cells += [fmt(e.get(f"z_centered_{t}")) for t in thr_cols]
        if has_gamma:
            g = e.get("gamma_hat")
            nn = e.get("n_needed_C2_gamma")
            cells += [fmt(g, 3), "--" if g is None else ("∞ (γ̂≤0)" if nn is None else str(nn)),
                      "--" if g is None else ("✓" if e.get("C2_gamma") else "✗")]
        out.append("| " + " | ".join(cells) + " |")
    out.append("")
    out.append("z = (null_mean − PR) / null_std (row-shuffle null, 500 perms, seed 0); sig = z > 2. "
               "Centered columns are the pre-specified test.")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mapping", help="JSON list of {model, params, pooled, centered[, sweeps, marker]}")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--emit_mapping_template", metavar="ARCHIVE_ROOT",
                    help="write table2_mapping.template.json for the 13 plan runs under ARCHIVE_ROOT and exit")
    ap.add_argument("--sweeps_root", default=None,
                    help="with --emit_mapping_template: where run_sweeps.py outputs live (<root>/<run>/sweeps.json)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.emit_mapping_template:
        root = Path(args.emit_mapping_template)
        tmpl = []
        for name, params, run in PLAN_RUNS:
            ent = dict(model=name, params=params, pooled=str(root / run / "analysis.json"),
                       centered=str(root / run / "analysis_centered.json"))
            if run.startswith("Qwen_Qwen2.5-72B"):
                ent["centered"] = "FILL_IN: $SCRATCH path to the 72B analysis_centered.json"
            if args.sweeps_root:
                ent["sweeps"] = str(Path(args.sweeps_root) / run / "sweeps.json")
            if name.startswith("gemma-4-31B"):
                ent["marker"] = r"$^\dagger$"
            tmpl.append(ent)
        p = out_dir / "table2_mapping.template.json"
        p.write_text(json.dumps(tmpl, indent=2) + "\n")
        print(f"Wrote {p}")
        return 0

    if not args.mapping:
        ap.error("--mapping is required")
    mapping = json.loads(Path(args.mapping).read_text())
    rows = build_rows(mapping)
    (out_dir / "table2_centered.tex").write_text(to_tex(rows))
    (out_dir / "table2_centered.md").write_text(to_md(rows))
    print(f"Wrote {out_dir / 'table2_centered.tex'} and {out_dir / 'table2_centered.md'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
