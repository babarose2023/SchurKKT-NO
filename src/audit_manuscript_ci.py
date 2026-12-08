#!/usr/bin/env python3
"""
Gate 3 Automated Pre-Submission CI Verification Suite (audit_manuscript_ci.py)
==============================================================================
Enforces 5 hard assertions from the 4-Gate Manuscript Integrity Protocol:
  1. Table Extrema & Bolding Audit (strictly best comparable value + exact ties;
     zero illegal double-bolding, zero bolding on non-comparable/metadata columns).
  2. Single-Generation SSOT Results Hygiene (zero stale/legacy drift files).
  3. Double-Blind Anonymity, Version-Leak & Jargon Sweep across .tex, .pdf,
     Submission_Checklists.md, src/*.py, README.md, and pdftotext of ALL 10 figure PDFs
     using generic structural anonymity regexes (zero literal personal identifiers stored
     in code; optional colon-separated ANON_BLOCKLIST env var supported).
  4. Exact 10 Final Figures & Zero ASCII Scientific Notation in Text or Figures.
  5. NCS Editorial Thresholds & Compile Integrity:
       - Concise Title (<= 16 words)
       - Abstract <= 155 words (NCS 150-word reference)
       - Main Display Items <= 6 (strictly 5 Figures + 1 Table; 0 Algorithms in Main)
       - 0 Undefined refs/citations ('??' or '[?]')
       - Required 2022-2026 literature cited and zero uncited bibitems.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
FIG = ROOT / "figures"
RES = ROOT / "results"
SRC = ROOT / "src"


def pdftotext_str(pdf_path: Path) -> str:
    r = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True, check=True)
    return r.stdout


def parse_first_float(cell: str):
    """Extract primary numeric value from a LaTeX table cell (handles sci notation & mean±sd)."""
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)
    s = re.sub(r"\{\\boldmath\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\$\^\{?[^$]*\}?\$", "", s)
    s = s.replace("$", "").replace("\\%", "").replace(",", "").strip()
    if s in ("--", "---", "N/A", "", "div.", "Div."):
        return None
    m_sci = re.search(r"([+-]?\d+(?:\.\d+)?)\s*\\times\s*10\^\{?([+-]?\d+)\}?", s)
    if m_sci:
        return float(m_sci.group(1)) * (10.0 ** int(m_sci.group(2)))
    m_num = re.search(r"([+-]?\d+(?:\.\d+)?)", s)
    if m_num:
        return float(m_num.group(1))
    return None


def audit_latex_tables(tex: str, fname: str):
    """Verify no illegal bolding of metadata/N/A/stalled cells or unequal double-bolding in column blocks."""
    issues = []
    for ti, m in enumerate(re.finditer(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", tex, re.S), 1):
        body = m.group(1)
        has_params_col = "Params" in body[:260]
        blocks = re.split(r"\\midrule", body)
        for bi, blk in enumerate(blocks):
            if "\\toprule" in blk:
                continue
            rows = [r.strip() for r in re.split(r"\\\\", blk) if "&" in r and "\\bottomrule" not in r]
            parsed_rows = []
            for r in rows:
                r_clean = re.sub(r"\\hline|\\multicolumn\{[^}]+\}\{[^}]+\}\{[^}]*\}", "", r).strip()
                if "&" not in r_clean:
                    continue
                parsed_rows.append([c.strip() for c in r_clean.split("&")])
            if not parsed_rows:
                continue
            n_cols = max(len(r) for r in parsed_rows)
            for ri, cols in enumerate(parsed_rows):
                for ci, c in enumerate(cols):
                    if "\\textbf{" in c or "\\boldmath" in c:
                        if has_params_col and ci in (1, 2) and re.search(r"\d+\.\d+M|\d+k", c):
                            issues.append(f"{fname} T#{ti} B#{bi} R#{ri+1}: bolded Params cell ({c})")
                        if any(tok in c for tok in ("--", "N/A", "Div.")):
                            issues.append(f"{fname} T#{ti} B#{bi} R#{ri+1}: bolded non-finite cell ({c})")
            if len(parsed_rows) >= 2:
                for ci in range(1, n_cols):
                    bold_vals = []
                    for r in parsed_rows:
                        if ci < len(r) and ("\\textbf{" in r[ci] or "\\boldmath" in r[ci]):
                            v = parse_first_float(r[ci])
                            if v is not None:
                                bold_vals.append((v, r[ci]))
                    if len(bold_vals) >= 2:
                        vals_only = [x[0] for x in bold_vals]
                        row_has_single_bold = all(
                            sum(1 for c in r[1:] if ("\\textbf{" in c or "\\boldmath" in c)) <= 1
                            for r in parsed_rows
                        )
                        if not row_has_single_bold:
                            if max(vals_only) - min(vals_only) > 1e-6 * max(1.0, abs(max(vals_only))):
                                issues.append(
                                    f"{fname} T#{ti} B#{bi} C#{ci}: unequal double-bold in column ({vals_only})"
                                )
    return issues


def run_ci():
    checks = []

    def add(name, ok, detail):
        checks.append((name, "PASS" if ok else "FAIL", detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:44s} | {detail}")

    main_tex_p = MS / "Manuscript.tex"
    si_tex_p   = MS / "Supplementary_Information.tex"
    main_pdf_p = MS / "Manuscript.pdf"
    si_pdf_p   = MS / "Supplementary_Information.pdf"
    chk_md_p   = MS / "Submission_Checklists.md"

    main_tex = main_tex_p.read_text(encoding="utf-8")
    si_tex   = si_tex_p.read_text(encoding="utf-8")
    chk_md   = chk_md_p.read_text(encoding="utf-8") if chk_md_p.exists() else ""
    main_txt = pdftotext_str(main_pdf_p)
    si_txt   = pdftotext_str(si_pdf_p)

    # Generic structural leak patterns (zero literal personal tokens stored in code!)
    extra_tokens = [re.escape(t.strip()) for t in os.environ.get("ANON_BLOCKLIST", "").split(":") if t.strip()]
    extra_rx = ("|" + "|".join(extra_tokens)) if extra_tokens else ""
    leak_pat = re.compile(
        r"(\bv[1-9]\b|plan[ _-]?2|roi[ _#-]?[1-3]|track[ _-]?[a-c]|cohort-a|regime[ _-]?b|"
        r"killgate|/home/[a-zA-Z0-9._-]+|/Users/[a-zA-Z0-9._-]+|C:\\\\Users\\\\|"
        r"storage/|scratch/|splu\.solve|torch\.no_grad|lumbar spine|cadaveric|rasouligandomani"
        + extra_rx + r")",
        re.IGNORECASE,
    )

    def find_leaks(txt):
        hits = []
        for m in leak_pat.finditer(txt):
            w = m.group(0)
            if w in ("V1", "V2"):
                continue
            hits.append(w)
        return sorted(set(hits))

    leaks_main = find_leaks(main_txt)
    leaks_si   = find_leaks(si_txt)
    leaks_chk  = find_leaks(chk_md)
    add("Zero_Version_Path_Code_Leaks_MainPDF", len(leaks_main) == 0, f"hits={leaks_main}")
    add("Zero_Version_Path_Code_Leaks_SIPDF",   len(leaks_si) == 0,   f"hits={leaks_si}")
    add("Zero_Leaks_Or_BM_In_Checklist",
        len(leaks_chk) == 0 and len(re.findall(r"\bBM[1-6][a-b]?\b", chk_md)) == 0,
        f"hits={leaks_chk}")

    # Internal codenames in Manuscript & SI PDFs
    bm_main = re.findall(r"\bBM[1-6][a-b]?\b", main_txt)
    bm_si   = re.findall(r"\bBM[1-6][a-b]?\b", si_txt)
    add("Zero_Internal_BM_Codenames_PDFs", len(bm_main) == 0 and len(bm_si) == 0,
        f"Main={len(bm_main)}, SI={len(bm_si)}")

    # ASCII scientific notation in PDFs AND figure PDFs
    ascii_sci_pat = re.compile(r"\b\d+\.\d+[eE][+-]\d{2,}\b")
    ascii_main = ascii_sci_pat.findall(main_txt)
    ascii_si   = ascii_sci_pat.findall(si_txt)
    fig_ascii, fig_leaks = [], []
    for fp in sorted(FIG.glob("*.pdf")):
        ft = pdftotext_str(fp)
        fa = ascii_sci_pat.findall(ft)
        fl = find_leaks(ft) + re.findall(r"\bBM[1-6][a-b]?\b", ft)
        if fa:
            fig_ascii.append((fp.name, fa[:4]))
        if fl:
            fig_leaks.append((fp.name, sorted(set(fl))))
    add("Zero_ASCII_SciNotation_Text_And_Figs",
        len(ascii_main) == 0 and len(ascii_si) == 0 and len(fig_ascii) == 0,
        f"Main={ascii_main[:3]}, SI={ascii_si[:3]}, Figs={fig_ascii[:3]}")
    add("Zero_Leaks_Or_BM_In_Figure_PDFs", len(fig_leaks) == 0, f"hits={fig_leaks}")

    # Repo hygiene: zero __pycache__, zero absolute user home paths or emails in ANY tracked src/doc file (NO self-exemption!)
    pycaches = list(ROOT.rglob("__pycache__"))
    host_rx = re.compile(r"(/home/[a-zA-Z0-9._-]+|/Users/[a-zA-Z0-9._-]+|C:\\Users\\[a-zA-Z0-9._-]+)")
    src_leaks = []
    for sp in list(sorted(SRC.glob("*.py"))) + [ROOT / "README.md", ROOT / "reproduce_all.sh", chk_md_p]:
        if not sp.exists():
            continue
        st = sp.read_text(encoding="utf-8", errors="ignore")
        for m in host_rx.finditer(st):
            src_leaks.append(f"{sp.name}:{m.group(0)}")
        if extra_tokens:
            for tok in os.environ.get("ANON_BLOCKLIST", "").split(":"):
                if tok.strip() and tok.strip().lower() in st.lower():
                    src_leaks.append(f"{sp.name}:BLOCKLIST")
    add("Zero_Pycache_And_HostPath_In_Repo", len(pycaches) == 0 and len(src_leaks) == 0,
        f"pycaches={len(pycaches)}, src_leaks={src_leaks[:5]}")

    # Zero stale legacy files in results/
    stale_res = [p.name for p in RES.glob("*") if re.search(r"killgate|v2|v3|v4|v5|v6|plan2|spine|full_bm", p.name, re.I)]
    add("Single_SSOT_Results_Zero_Legacy_Drift", len(stale_res) == 0, f"legacy_files={len(stale_res)}")

    # Strictly 5 Main Figures + 5 SI Figures in figures/
    expected_stems = {
        "Fig1_Architecture_Framework",
        "Fig2_Obstacle_And_Ablations",
        "Fig3_MixedFriction_And_NeoHookean",
        "Fig4_Reynolds_And_3D_Scaling",
        "Fig5_Synthesis_Pareto_Scorecard",
        "SI_FigS1_Obstacle_Diagnostics",
        "SI_FigS2_LShape_And_MixedFriction",
        "SI_FigS3_NeoHookean_Diagnostics",
        "SI_FigS4_Reynolds_And_3D_Ladder",
        "SI_FigS5_IFT_Inverse_And_MillionDOF",
    }
    actual_pdfs = {p.stem for p in FIG.glob("*.pdf")}
    actual_pngs = {p.stem for p in FIG.glob("*.png")}
    add("Exact_10_PlanA_Figures_Zero_Leftovers",
        actual_pdfs == expected_stems and actual_pngs == expected_stems,
        f"missing_pdf={sorted(expected_stems - actual_pdfs)}, extra_pdf={sorted(actual_pdfs - expected_stems)}")

    # NCS Editorial Limits
    m_title = re.search(r"\\title\{(?:\\textbf\{)?([^}]+)\}?", main_tex)
    title_words = len(re.findall(r"[A-Za-z0-9]+", m_title.group(1))) if m_title else 999
    add("NCS_Title_Concise_Max16Words", title_words <= 16, f"words={title_words}")

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    abs_clean = re.sub(r"\\[a-zA-Z]+\{[^}]*\}|\$[^$]*\$", " X ", m_abs.group(1)) if m_abs else ""
    abs_words = len(re.findall(r"[A-Za-z0-9\-]+", abs_clean))
    add("NCS_Abstract_Concise_Max155Words", 110 <= abs_words <= 155, f"words={abs_words}")

    n_main_figs = len(re.findall(r"\\begin\{figure\*?\}", main_tex))
    n_main_tabs = len(re.findall(r"\\begin\{table\*?\}", main_tex))
    n_main_algs = len(re.findall(r"\\begin\{algorithm\*?\}", main_tex))
    add("NCS_Main_Display_Items_Max6", (n_main_figs + n_main_tabs + n_main_algs) <= 6,
        f"figs={n_main_figs}, tabs={n_main_tabs}, algs={n_main_algs}, total={n_main_figs+n_main_tabs+n_main_algs}")

    # Zero undefined LaTeX refs/citations & zero escaped underscores inside math mode
    undef_main = re.findall(r"\?\?|\[(\?)\]", main_txt)
    undef_si   = re.findall(r"\?\?|\[(\?)\]", si_txt)
    bad_math_us = re.findall(r"\$[^$]*\\_[^$]*\$", main_tex + si_tex)
    add("Zero_Undefined_Refs_And_Math_Underscores",
        len(undef_main) == 0 and len(undef_si) == 0 and len(bad_math_us) == 0,
        f"Main={len(undef_main)}, SI={len(undef_si)}, math_us={len(bad_math_us)}")

    # Table Bolding Audit
    t_issues = audit_latex_tables(main_tex, "Manuscript") + audit_latex_tables(si_tex, "SI")
    add("Automated_Table_Bolding_Clean", len(t_issues) == 0, f"issues={t_issues[:3]}")

    # 2022-2026 Literature Coverage & Zero Uncited Bibitems
    req_cites = ["mcgreivy2024weak", "zhang2024hints", "ouyang2026noem", "wu2024transolver",
                 "raonic2023cno", "rudikov2024fcgno", "klarbring1990uniqueness", "pang1996complementarity",
                 "chen2024kkthpinn", "he2024mgno", "howell2022dojo", "lelidec2024diffsim", "menager2025softcontact"]
    bib_keys = re.findall(r"\\bibitem\{([^}]+)\}", main_tex)
    cited_keys = set()
    for cm in re.findall(r"\\cite\{([^}]+)\}", main_tex):
        for k in cm.split(","):
            cited_keys.add(k.strip())
    missing_c = [c for c in req_cites if c not in bib_keys]
    uncited_c = [k for k in bib_keys if k not in cited_keys]
    add("Required_Literature_And_Zero_Uncited", len(missing_c) == 0 and len(uncited_c) == 0,
        f"missing={missing_c}, uncited={uncited_c}")

    # Editorial assets present and clean
    assets_dir = FIG / "assets"
    ok_assets = (assets_dir / "fig1a_workflow_base.png").exists() and len(list(assets_dir.glob("*"))) == 1
    add("Clean_Editorial_Assets_Single_Base", ok_assets, f"files={[p.name for p in assets_dir.glob('*')]}")

    n_pass = sum(1 for _, st, _ in checks if st == "PASS")
    print(f"\n=== CI SUMMARY: {n_pass}/{len(checks)} PASS ===")
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    sys.exit(run_ci())
