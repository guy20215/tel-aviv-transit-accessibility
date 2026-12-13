# -*- coding: utf-8 -*-
"""
generate_all_visualizations.py
==============================
קוד מלא להרצה על הנתונים האמיתיים (dashboard_data.json + Business_TLV_csv.csv)
המפיק את כל 10 הוויזואליזציות של הפרויקט (שלב 3 + שלב 4):
  - מטלה 1א (נבחרה):  Linked Scatter + Box/Strip Plot (נגישות מול שימוש בתח"צ + רמת חיים)
  - מטלה 1ב (חלופה):  Sorted Multi-Attribute Matrix Heatmap (56 שכונות × 4 מדדים)
  - מטלה 2א (נבחרה):  Vulnerability Risk Quadrant (Popout) + פרופיל 5 המוגבלויות
  - מטלה 2ב (חלופה):  Stacked Bar של 5 המוגבלויות ממוין לפי נגישות
  - מטלה 3א (נבחרה):  Head-to-Head Grouped Bar (5 רכיבי נגישות) + 100% Stacked Commute
  - מטלה 3ב (חלופה):  Radar / Spider Chart ל-5 רכיבי הנגישות
  - מטלה 4א (נבחרה):  Ranked IQR Range / Dumbbell Plot (P25-P75 + חציון ל-15 ענפים)
  - מטלה 4ב (חלופה):  מפת 39,401 נקודות בתי העסק צבועות לפי ענף (הדגמת Overplotting)
  - מטלה 5א (נבחרה):  מפת בועות מרחבית + פער צפיפות עסקים מול כיסוי + השוואת 5 אזורים
  - מטלה 5ב (חלופה):  Bivariate 3x3 Choropleth/Tile Map (צפיפות עסקים × כיסוי תח"צ)

הרצה:
    python generate_all_visualizations.py
פלט:
    תיקיית viz_outputs/ ובה 10 קובצי PNG ברזולוציה גבוהה (200 DPI) לשיבוץ ישיר בדו"ח.
"""

import json
import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 1. תמיכה מדויקת בעברית (RTL + סוגריים + מספרים/אנגלית) ב-Matplotlib
# ------------------------------------------------------------------------------
try:
    from bidi.algorithm import get_display as _bidi_display
    def heb(text):
        return _bidi_display(str(text))
except ImportError:
    _HEB_RE = re.compile(r"[\u0590-\u05FF]")
    _LTR_RUN = re.compile(r"[A-Za-z0-9_]+(?:[.,:%₪/+\-–=×<>]+[A-Za-z0-9_]*)*")
    _PAIR_SWAP = str.maketrans("()[]{}", ")(][}{")

    def _reverse_rtl_line(line):
        # Preserve LTR runs (English words, numbers, Access_Score, 0-100, etc.) intact,
        # while reversing the overall RTL visual order and mirroring brackets properly.
        parts = []
        pos = 0
        for m in _LTR_RUN.finditer(line):
            if m.start() > pos:
                chunk = line[pos:m.start()]
                parts.append(chunk[::-1].translate(_PAIR_SWAP))
            parts.append(m.group(0))
            pos = m.end()
        if pos < len(line):
            parts.append(line[pos:][::-1].translate(_PAIR_SWAP))
        return "".join(reversed(parts))

    def heb(text):
        s = str(text)
        if not _HEB_RE.search(s):
            return s
        return "\n".join(_reverse_rtl_line(ln) if _HEB_RE.search(ln) else ln for ln in s.split("\n"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.labelcolor": "#334155",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})

ZONE_COLORS = {
    "צפון עבר הירקון": "#0284c7",
    "מרכז העיר": "#1d4ed8",
    "מזרח העיר": "#0f766e",
    "דרום העיר": "#d97706",
    "יפו": "#7c3aed",
}

HITECH_CATS = {
    '"משרד לתכנון, הנדסה ונדל"ן"',
    "משרד לשירותים פיננסים",
    "בתי תוכנה",
    "משרד מחשוב וטכנולוגיה",
}

def map_sector(cat):
    c = str(cat)
    if c in HITECH_CATS:
        return "הייטק, פיננסים והנדסה"
    if "משרד" in c or "עורכי דין" in c:
        return "משרדים ושירותים מקצועיים"
    if any(k in c for k in ["מסעדות", "קפה", "מזון", "מאפיה"]):
        return "מסעדנות, קפה ומזון"
    if any(k in c for k in ["תעשייה", "מלאכה", "מוסך", "מחסן", "מחסנים"]):
        return "תעשייה, מלאכה ולוגיסטיקה"
    if any(k in c for k in ["מרפאה", "רפוא", "בריאות"]):
        return "בריאות ורפואה"
    if any(k in c for k in ["בתי ספר", "חינוך", "מכללה"]):
        return "חינוך והשכלה"
    if any(k in c for k in ["מסחר", "חנות", "ביגוד", "תכשיטים"]):
        return "מסחר וקמעונאות"
    if any(k in c for k in ["אמן", "גלריה", "כושר", "ספורט"]):
        return "תרבות, אמנות וספורט"
    return "אחר"


def load_data():
    with open("dashboard_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data["neighborhoods"])
    df_ranked = df[df["Access_Score"].notna()].copy().reset_index(drop=True)
    cats = pd.DataFrame(data["business_categories"])
    return data, df_ranked, cats


# ==============================================================================
# מטלה 1א (נבחרה): Linked Scatter + Box/Strip Plot
# ==============================================================================
def plot_1a(df, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.55, 1]})
    fig.suptitle(heb('מטלה 1א (נבחרה למימוש): ציון נגישות מול שימוש בתח"צ והתפלגות לפי רמת חיים'),
                 fontsize=13, fontweight="bold", y=0.98)

    for z, col in ZONE_COLORS.items():
        g = df[df["geo_zone"] == z]
        sizes = 35 + 240 * (g["pop_approx"] / df["pop_approx"].max())
        ax1.scatter(g["Access_Score"], g["PT_Public_pcnt"], s=sizes, color=col,
                    alpha=0.85, edgecolors="white", linewidth=0.9, label=heb(z))

    ax1.axvline(33.3, color="#94a3b8", linestyle="--", linewidth=1.3)
    ax1.axvline(66.7, color="#94a3b8", linestyle="--", linewidth=1.3)
    ax1.text(16, 51.5, heb("נגישות נמוכה"), ha="center", fontsize=9, color="#991b1b", fontweight="bold")
    ax1.text(50, 51.5, heb("נגישות בינונית"), ha="center", fontsize=9, color="#92400e", fontweight="bold")
    ax1.text(84, 51.5, heb("נגישות גבוהה"), ha="center", fontsize=9, color="#166534", fontweight="bold")

    rho, pval = spearmanr(df["Access_Score"], df["PT_Public_pcnt"])
    m, b = np.polyfit(df["Access_Score"], df["PT_Public_pcnt"], 1)
    xs = np.linspace(0, 100, 100)
    ax1.plot(xs, m * xs + b, color="#0f172a", linestyle=":", linewidth=1.6, alpha=0.7)
    ax1.text(3, 46.5, f"Spearman rho = {rho:+.3f} (p = {pval:.4f})", fontsize=9.5,
             bbox=dict(boxstyle="round,pad=0.35", fc="#eff6ff", ec="#bfdbfe"))

    for name in ["גני שרונה", "יפו ד' (גבעת התמרים)", "רמת אביב ג'", "עזרא והארגזים (ופארק דרום)", "התקווה"]:
        row = df[df["nameSchuna"] == name]
        if len(row):
            r = row.iloc[0]
            short = name.split("(")[0].strip()
            ax1.annotate(heb(short), (r["Access_Score"], r["PT_Public_pcnt"]),
                         xytext=(5, 5), textcoords="offset points", fontsize=8, color="#1e293b")

    ax1.set_xlim(-2, 103)
    ax1.set_ylim(0, 55)
    ax1.set_xlabel(heb("ציון נגישות משוקלל (Access_Score, 0-100)"))
    ax1.set_ylabel(heb("אחוז שימוש בתחבורה ציבורית (%)"))
    ax1.grid(color="#f1f5f9", linewidth=0.9)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5, title=heb("אזור בעיר"))

    levels = ["נמוכה", "בינונית", "גבוהה"]
    lcolors = ["#dc2626", "#d97706", "#1d4ed8"]
    data_box = [df[df["living_standard"] == lv]["Access_Score"].values for lv in levels]
    bp = ax2.boxplot(data_box, patch_artist=True, widths=0.45,
                     medianprops=dict(color="#0f172a", linewidth=2))
    for patch, col in zip(bp["boxes"], lcolors):
        patch.set_facecolor(col)
        patch.set_alpha(0.25)
        patch.set_edgecolor(col)
    rng = np.random.default_rng(42)
    for idx, (vals, col) in enumerate(zip(data_box, lcolors), start=1):
        jitter = rng.normal(0, 0.06, size=len(vals))
        ax2.scatter(np.full_like(vals, idx) + jitter, vals, color=col, alpha=0.8, s=36, edgecolors="white", linewidth=0.6)

    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels([heb(f"רמת חיים {lv}") for lv in levels], fontsize=9.5)
    ax2.set_ylabel(heb("ציון נגישות (Access_Score)"))
    ax2.set_title(heb("התפלגות הנגישות לפי קבוצת רמת חיים"), fontsize=11, pad=10)
    ax2.set_ylim(-2, 105)
    ax2.grid(axis="y", color="#f1f5f9")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(out_dir, "viz_1A_chosen.png"), dpi=200)
    plt.close()


# ==============================================================================
# מטלה 1ב (חלופה): Sorted Multi-Attribute Matrix Heatmap
# ==============================================================================
def plot_1b(df, out_dir):
    dfs = df.sort_values("Access_Score", ascending=False).reset_index(drop=True)
    cols = ["Access_Score", "monthly_median_wage", "PT_Public_pcnt", "age_median"]
    col_labels = [heb("ציון נגישות"), heb("שכר חודשי חציוני"), heb('שימוש בתח"צ (%)'), heb("גיל חציוני")]

    mat = np.zeros((len(dfs), len(cols)))
    for j, c in enumerate(cols):
        v = dfs[c].values.astype(float)
        mat[:, j] = (v - np.nanmin(v)) / (np.nanmax(v) - np.nanmin(v) + 1e-9)

    fig, ax = plt.subplots(figsize=(9.5, 13.5))
    cmap = LinearSegmentedColormap.from_list("tlv_blue", ["#f8fafc", "#93c5fd", "#2563eb", "#1e3a8a"])
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(dfs)))
    ax.set_yticklabels([heb(n) for n in dfs["nameSchuna"]], fontsize=7.5)

    for i in range(len(dfs)):
        for j, c in enumerate(cols):
            raw_val = dfs.loc[i, c]
            txt = f"{raw_val:,.0f}" if c == "monthly_median_wage" else f"{raw_val:.1f}"
            color_txt = "white" if mat[i, j] > 0.62 else "#0f172a"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.8, color=color_txt)

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label(heb("ערך מנורמל בעמודה (0-1)"), fontsize=9)
    ax.set_title(heb("מטלה 1ב (חלופה): מפת חום מדורגת של 56 השכונות × 4 מדדים"),
                 fontsize=12.5, fontweight="bold", pad=28)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_1B_alt.png"), dpi=200)
    plt.close()


# ==============================================================================
# מטלה 2א (נבחרה): Vulnerability Risk Quadrant (Popout) + 5-Disability Profile
# ==============================================================================
def plot_2a(df, city_stats, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.suptitle(heb("מטלה 2א (נבחרה למימוש): רביעי סיכון (הליכה + ראייה מול נגישות) ופרופיל 5 המוגבלויות"),
                 fontsize=13, fontweight="bold", y=0.98)

    med_x = city_stats["median_access"]
    med_y = df["walk_see_pcnt"].median()
    prio = df[(df["Access_Score"] < med_x) & (df["walk_see_pcnt"] > med_y)]
    rest = df[~((df["Access_Score"] < med_x) & (df["walk_see_pcnt"] > med_y))]

    max_y = df["walk_see_pcnt"].max() * 1.15
    ax1.add_patch(mpatches.Rectangle((-2, med_y), med_x + 2, max_y - med_y,
                                     facecolor="#dc2626", alpha=0.08, zorder=0))
    ax1.axvline(med_x, color="#94a3b8", linestyle="--", linewidth=1.3)
    ax1.axhline(med_y, color="#94a3b8", linestyle="--", linewidth=1.3)

    ax1.scatter(rest["Access_Score"], rest["walk_see_pcnt"],
                s=35 + rest["Bus_pcnt"] * 5, color="#64748b", alpha=0.65, edgecolors="white",
                label=heb("שאר השכונות"))
    ax1.scatter(prio["Access_Score"], prio["walk_see_pcnt"],
                s=45 + prio["Bus_pcnt"] * 5.5, color="#dc2626", alpha=0.92, edgecolors="white", linewidth=1.1,
                label=heb(f"מוקד עדיפות Popout (n={len(prio)})"))

    for _, r in prio.sort_values("walk_see_pcnt", ascending=False).head(8).iterrows():
        short = r["nameSchuna"].split(",")[0].split("(")[0].strip()
        ax1.annotate(heb(short), (r["Access_Score"], r["walk_see_pcnt"]),
                     xytext=(5, 4), textcoords="offset points", fontsize=8, color="#7f1d1d", fontweight="bold")

    ax1.text(28, max_y * 0.94, heb("אזור עדיפות להתערבות: מוגבלות גבוהה + נגישות נמוכה"),
             ha="center", fontsize=9, color="#991b1b", fontweight="bold")
    ax1.set_xlim(-2, 103)
    ax1.set_ylim(0, max_y)
    ax1.set_xlabel(heb("ציון נגישות (Access_Score, 0-100)"))
    ax1.set_ylabel(heb("קשיי הליכה + קשיי ראייה (% מבני 5+)"))
    ax1.grid(color="#f1f5f9")
    ax1.legend(loc="upper right", fontsize=8.5)

    d_keys = ["walk5_pcnt", "remember5_pcnt", "dress5_pcnt", "see5_pcnt", "hear5_pcnt"]
    c_keys = ["walk", "remember", "dress", "see", "hear"]
    d_labels = [heb(s) for s in ["קשיי הליכה", "קשיי זיכרון וריכוז", "קשיי לבוש ורחצה", "קשיי ראייה", "קשיי שמיעה"]]
    prio_means = [prio[k].mean() for k in d_keys]
    city_means = [city_stats["mean_disabilities"][k] for k in c_keys]
    y_pos = np.arange(len(d_keys))

    ax2.barh(y_pos, prio_means, height=0.55, color="#dc2626", alpha=0.85, label=heb("ממוצע שכונות העדיפות"))
    ax2.scatter(city_means, y_pos, color="#0f172a", marker="D", s=70, zorder=5, label=heb("ממוצע תל אביב"))
    for i, val in enumerate(prio_means):
        ax2.text(val + 0.18, i, f"{val:.2f}%", va="center", fontsize=9, color="#7f1d1d", fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(d_labels, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel(heb("אחוז מבני 5 ומעלה (%)"))
    ax2.set_xlim(0, max(prio_means) * 1.28)
    ax2.set_title(heb("פרופיל 5 המוגבלויות במוקדי העדיפות מול ממוצע העיר"), fontsize=10.5, pad=10)
    ax2.grid(axis="x", color="#f1f5f9")
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(out_dir, "viz_2A_chosen.png"), dpi=200)
    plt.close()


# ==============================================================================
# מטלה 2ב (חלופה): Stacked Bar of 5 Disabilities Sorted by Access Score
# ==============================================================================
def plot_2b(df, out_dir):
    dfs = df.dropna(subset=["walk5_pcnt", "see5_pcnt", "hear5_pcnt", "dress5_pcnt", "remember5_pcnt"]) \
            .sort_values("Access_Score", ascending=True).reset_index(drop=True)
    d_cols = ["walk5_pcnt", "remember5_pcnt", "dress5_pcnt", "see5_pcnt", "hear5_pcnt"]
    d_names = ["קשיי הליכה", "זיכרון וריכוז", "לבוש ורחצה", "קשיי ראייה", "קשיי שמיעה"]
    d_colors = ["#1d4ed8", "#0284c7", "#0f766e", "#d97706", "#dc2626"]

    fig, ax = plt.subplots(figsize=(15, 6.2))
    x = np.arange(len(dfs))
    bottom = np.zeros(len(dfs))
    for col, nm, clr in zip(d_cols, d_names, d_colors):
        vals = dfs[col].values
        ax.bar(x, vals, bottom=bottom, width=0.78, color=clr, alpha=0.88, label=heb(nm))
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([heb(f"{r['nameSchuna'][:14]} ({r['Access_Score']:.0f})") for _, r in dfs.iterrows()],
                       rotation=75, ha="right", fontsize=7.2)
    ax.set_ylabel(heb("סכום מצטבר של אחוזי 5 מוגבלויות (חופפות!)"))
    ax.set_title(heb("מטלה 2ב (חלופה): עמודות מוערמות 5-שכבות ממוינות לפי ציון נגישות (מדגים צפיפות ובעיית בסיס לא-מיושר)"),
                 fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="upper right", ncol=5, fontsize=8.5)
    ax.grid(axis="y", color="#f1f5f9")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_2B_alt.png"), dpi=200)
    plt.close()


# ==============================================================================
# מטלה 3א (נבחרה): Head-to-Head Grouped Bar + 100% Stacked Commute Bar
# ==============================================================================
def plot_3a(df, city_stats, out_dir, nbhd_a="גני שרונה", nbhd_b="לבנה וידידיה"):
    a = df[df["nameSchuna"] == nbhd_a].iloc[0]
    b = df[df["nameSchuna"] == nbhd_b].iloc[0]
    cm = city_stats["mean_components"]
    cc = city_stats["mean_commute"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4))
    fig.suptitle(heb(f"מטלה 3א (נבחרה למימוש): השוואה ממוקדת — {nbhd_a} מול {nbhd_b} והממוצע העירוני"),
                 fontsize=13, fontweight="bold", y=0.98)

    comp_keys = ["c_service", "c_supply", "c_cover", "c_prox", "c_lanes"]
    comp_labels = [heb(s) for s in ["תדירות וקווים (30%)", "היצע תחנות (20%)", "כיסוי מרחבי (20%)", "קרבה להליכה (20%)", 'נתיבי תח"צ (10%)']]
    y = np.arange(len(comp_keys))
    h = 0.34

    ax1.barh(y - h/2, [a[k] for k in comp_keys], height=h, color="#1d4ed8", label=heb(f"{nbhd_a} ({a['Access_Score']})"))
    ax1.barh(y + h/2, [b[k] for k in comp_keys], height=h, color="#d97706", label=heb(f"{nbhd_b} ({b['Access_Score']})"))
    ax1.scatter([cm[k] for k in comp_keys], y, color="#0f172a", marker="D", s=65, zorder=5, label=heb("ממוצע תל אביב"))
    ax1.set_yticks(y)
    ax1.set_yticklabels(comp_labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.set_xlabel(heb("ציון רכיב (0-100)"))
    ax1.set_title(heb("פירוק 5 רכיבי מודל הנגישות על סולם אחיד"), fontsize=11, pad=10)
    ax1.grid(axis="x", color="#f1f5f9")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8.5)

    rows_lbl = [heb(nbhd_a), heb(nbhd_b), heb("ממוצע תל אביב")]
    modes = [
        ("רכב פרטי", [a["Car_Private_pcnt"], b["Car_Private_pcnt"], cc["car"]], "#475569"),
        ("תחבורה ציבורית", [a["PT_Public_pcnt"], b["PT_Public_pcnt"], cc["pt"]], "#1d4ed8"),
        ("הליכה ואופניים", [a["Active_Micro_pcnt"], b["Active_Micro_pcnt"], cc["active"]], "#0f766e"),
        ("אחר", [a["Other_Transport_pcnt"], b["Other_Transport_pcnt"], cc["other"]], "#cbd5e1"),
    ]
    y2 = np.arange(3)
    left = np.zeros(3)
    for name, vals, clr in modes:
        arr = np.array(vals, dtype=float)
        ax2.barh(y2, arr, left=left, height=0.48, color=clr, label=heb(name))
        for i, v in enumerate(arr):
            if v >= 9:
                tcol = "#0f172a" if clr == "#cbd5e1" else "white"
                ax2.text(left[i] + v/2, i, f"{v:.0f}%", ha="center", va="center", color=tcol, fontsize=9, fontweight="bold")
        left += arr

    ax2.set_yticks(y2)
    ax2.set_yticklabels(rows_lbl, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 102)
    ax2.set_xlabel(heb("אחוז מהמועסקים (%)"))
    ax2.set_title(heb("התפלגות אמצעי הגעה לעבודה (100%)"), fontsize=11, pad=10)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=4, fontsize=8.5)

    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    plt.savefig(os.path.join(out_dir, "viz_3A_chosen.png"), dpi=200)
    plt.close()


# ==============================================================================
# מטלה 3ב (חלופה): Radar / Spider Chart ל-5 רכיבי הנגישות
# ==============================================================================
def plot_3b(df, city_stats, out_dir, nbhd_a="גני שרונה", nbhd_b="לבנה וידידיה"):
    a = df[df["nameSchuna"] == nbhd_a].iloc[0]
    b = df[df["nameSchuna"] == nbhd_b].iloc[0]
    cm = city_stats["mean_components"]

    comp_keys = ["c_service", "c_supply", "c_cover", "c_prox", "c_lanes"]
    comp_labels = [heb(s) for s in ["תדירות וקווים", "היצע תחנות", "כיסוי מרחבי", "קרבה להליכה", 'נתיבי תח"צ']]
    angles = np.linspace(0, 2 * np.pi, len(comp_keys), endpoint=False).tolist()
    angles += angles[:1]

    vals_a = [a[k] for k in comp_keys] + [a[comp_keys[0]]]
    vals_b = [b[k] for k in comp_keys] + [b[comp_keys[0]]]
    vals_c = [cm[k] for k in comp_keys] + [cm[comp_keys[0]]]

    fig, ax = plt.subplots(figsize=(7.5, 6.8), subplot_kw=dict(polar=True))
    ax.plot(angles, vals_a, color="#1d4ed8", linewidth=2.4, label=heb(f"{nbhd_a} ({a['Access_Score']})"))
    ax.fill(angles, vals_a, color="#1d4ed8", alpha=0.18)

    ax.plot(angles, vals_b, color="#d97706", linewidth=2.4, label=heb(f"{nbhd_b} ({b['Access_Score']})"))
    ax.fill(angles, vals_b, color="#d97706", alpha=0.22)

    ax.plot(angles, vals_c, color="#0f172a", linewidth=1.8, linestyle="--", label=heb("ממוצע תל אביב"))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(comp_labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_title(heb("מטלה 3ב (חלופה): תרשים רדאר (Radar) ל-5 רכיבי הנגישות"),
                 fontsize=12, fontweight="bold", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_3B_alt.png"), dpi=200)
    plt.close()


# ==============================================================================
# מטלה 4א (נבחרה): Ranked IQR Range / Dumbbell Plot ל-15 ענפי עסקים
# ==============================================================================
def plot_4a(cats, out_dir):
    cs = cats.sort_values("median", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 7.0))
    y = np.arange(len(cs))

    ax.hlines(y, cs["p10"], cs["p90"], color="#cbd5e1", linewidth=2.2, label=heb("טווח P10-P90"))
    ax.hlines(y, cs["p25"], cs["p75"], color="#60a5fa", linewidth=7.5, label=heb("טווח בין-רבעוני (P25-P75)"))
    ax.scatter(cs["median"], y, color="#1d4ed8", s=75, zorder=5, edgecolors="white", linewidth=1.2, label=heb("חציון מרחק (מ')"))

    for i, r in cs.iterrows():
        ax.text(r["p90"] + 3, i, f"{r['median']:.1f}m  ({r['pct_150m']:.0f}% <=150m | n={r['count']:,})",
                va="center", fontsize=8, color="#334155")

    ax.set_yticks(y)
    ax.set_yticklabels([heb(c) for c in cs["category"]], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 315)
    ax.set_xlabel(heb("מרחק הליכה אווירי לתחנת האוטובוס הקרובה (מטרים — נמוך = נגיש יותר)"))
    ax.set_title(heb("מטלה 4א (נבחרה למימוש): התפלגות מרחק הליכה לתחנה לפי ענף עסקים (39,401 בתי עסק)"),
                 fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", color="#f1f5f9")
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_4A_chosen.png"), dpi=200)
    plt.close()


# ==============================================================================
# מטלה 4ב (חלופה): מפת 39,401 נקודות עסקים צבועות לפי ענף (הדגמת Overplotting)
# ==============================================================================
def plot_4b(out_dir):
    fig, ax = plt.subplots(figsize=(8.2, 8.8))
    if os.path.exists("Business_TLV_csv.csv"):
        biz = pd.read_csv("Business_TLV_csv.csv", usecols=["שימוש", "מרכז Lon", "מרכז Lat"]).dropna()
        biz["sector"] = biz["שימוש"].apply(map_sector)
        sectors = [
            "מסחר וקמעונאות", "משרדים ושירותים מקצועיים", "מסעדנות, קפה ומזון",
            "הייטק, פיננסים והנדסה", "תעשייה, מלאכה ולוגיסטיקה",
            "תרבות, אמנות וספורט", "בריאות ורפואה", "חינוך והשכלה", "אחר"
        ]
        palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#17becf", "#999999"]
        for sec, col in zip(sectors, palette):
            sub = biz[biz["sector"] == sec]
            ax.scatter(sub["מרכז Lon"], sub["מרכז Lat"], s=2.2, alpha=0.35, color=col, label=heb(f"{sec} ({len(sub):,})"))
        n_txt = f"{len(biz):,}"
    else:
        n_txt = "0"
    ax.set_xlim(34.742, 34.855)
    ax.set_ylim(32.028, 32.145)
    ax.set_xlabel(heb("קו אורך (Longitude)"))
    ax.set_ylabel(heb("קו רוחב (Latitude)"))
    ax.set_title(heb(f"מטלה 4ב (חלופה שנפסלה): מפת {n_txt} נקודות עסקים ב-9 צבעים (מדגים Overplotting)"),
                 fontsize=10.5, fontweight="bold", pad=12)
    ax.legend(loc="upper left", markerscale=4, fontsize=7.8, frameon=True)
    ax.grid(color="#f1f5f9")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_4B_alt.png"), dpi=200)
    plt.close()


# ==============================================================================
# מטלה 5א (נבחרה): Spatial Bubble Map + Business Density vs Coverage Gap
# ==============================================================================
def plot_5a(df, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.4), gridspec_kw={"width_ratios": [1, 1.35]})
    fig.suptitle(heb('מטלה 5א (נבחרה למימוש): מפת בועות מרחבית + פער צפיפות עסקים מול כיסוי תח"צ'),
                 fontsize=13, fontweight="bold", y=0.98)

    cmap = LinearSegmentedColormap.from_list("acc_blue", ["#dbeafe", "#60a5fa", "#2563eb", "#1e3a8a"])
    sizes = 40 + 360 * np.sqrt(df["pop_approx"] / df["pop_approx"].max())
    sc = ax1.scatter(df["lon"], df["lat"], s=sizes, c=df["Access_Score"], cmap=cmap,
                     vmin=0, vmax=100, alpha=0.9, edgecolors="#0f172a", linewidth=0.6)
    cbar = plt.colorbar(sc, ax=ax1, fraction=0.045, pad=0.03)
    cbar.set_label(heb("ציון נגישות (0-100)"), fontsize=9)
    for name in ["גני שרונה", "רמת אביב ג'", "עזרא והארגזים (ופארק דרום)", "נוה שאנן", 'רמת החי"ל (ועתידים)', "יפו ד' (גבעת התמרים)"]:
        r = df[df["nameSchuna"] == name]
        if len(r):
            r = r.iloc[0]
            ax1.annotate(heb(name.split("(")[0].strip()), (r["lon"], r["lat"]),
                         xytext=(4, 4), textcoords="offset points", fontsize=7.8, fontweight="bold")
    ax1.set_xlim(34.742, 34.856)
    ax1.set_ylim(32.028, 32.142)
    ax1.set_xlabel(heb("קו אורך (Longitude)"))
    ax1.set_ylabel(heb("קו רוחב (Latitude)"))
    ax1.set_title(heb("מפת הנגישות המרחבית (גודל = אוכלוסייה, צבע = נגישות)"), fontsize=10.5)
    ax1.grid(color="#f1f5f9")

    valid = df[(df["biz_density"] > 0) & (df["c_cover"].notna())]
    ax2.add_patch(mpatches.Rectangle((300, -2), 7700, 72, facecolor="#d97706", alpha=0.08, edgecolor="#d97706", linestyle=":"))
    for z, col in ZONE_COLORS.items():
        g = valid[valid["geo_zone"] == z]
        sz = 45 + np.sqrt(g["hitech_pcnt"].fillna(0)) * 42
        ax2.scatter(g["biz_density"], g["c_cover"], s=sz, color=col, alpha=0.86, edgecolors="white", linewidth=0.8, label=heb(z))
    for name in ["נאות אפקה א'", "נוה שרת", "כרם התימנים", "פלורנטין", "גני שרונה", 'רמת החי"ל (ועתידים)']:
        r = valid[valid["nameSchuna"] == name]
        if len(r):
            r = r.iloc[0]
            ax2.annotate(heb(name.split("(")[0].strip()), (r["biz_density"], r["c_cover"]),
                         xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax2.set_xscale("log")
    ax2.set_xlim(1, 10000)
    ax2.set_ylim(-5, 108)
    ax2.text(1600, 18, heb("אזור פער: צפיפות עסקים גבוהה וכיסוי חלקי"), ha="center", fontsize=8.8, color="#92400e", fontweight="bold")
    ax2.set_xlabel(heb('צפיפות עסקים לקמ"ר (סקאלה לוגריתמית)'))
    ax2.set_ylabel(heb("ציון כיסוי מרחבי של תחנות (c_cover, 0-100)"))
    ax2.set_title(heb("פער כיסוי בעסקים צפופים (גודל = % הייטק וידע)"), fontsize=10.5)
    ax2.grid(color="#f1f5f9")
    ax2.legend(loc="lower left", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(out_dir, "viz_5A_chosen.png"), dpi=200)
    plt.close()


# ==============================================================================
# מטלה 5ב (חלופה): Bivariate 3x3 Spatial Map (צפיפות עסקים × כיסוי תח"צ)
# ==============================================================================
def plot_5b(df, out_dir):
    valid = df[df["c_cover"].notna()].copy()
    valid["b_bin"] = pd.qcut(valid["biz_density"].fillna(0), q=3, labels=[0, 1, 2]).astype(int)
    valid["c_bin"] = pd.qcut(valid["c_cover"], q=3, labels=[0, 1, 2]).astype(int)

    BIV = [
        ["#e8e8e8", "#e4acac", "#c85a5a"],
        ["#b0d5df", "#ad9ea5", "#985356"],
        ["#64acbe", "#627f8c", "#574249"],
    ]
    colors = [BIV[r["c_bin"]][r["b_bin"]] for _, r in valid.iterrows()]

    fig, ax = plt.subplots(figsize=(8.8, 8.2))
    ax.scatter(valid["lon"], valid["lat"], s=420, c=colors, marker="H", edgecolors="#334155", linewidth=0.8)
    for _, r in valid.iterrows():
        short = r["nameSchuna"].split(",")[0].split("(")[0].strip()[:10]
        ax.text(r["lon"], r["lat"] - 0.0022, heb(short), ha="center", va="top", fontsize=6.2, color="#1e293b")

    ax.set_xlim(34.742, 34.858)
    ax.set_ylim(32.026, 32.142)
    ax.set_xlabel(heb("קו אורך (Longitude)"))
    ax.set_ylabel(heb("קו רוחב (Latitude)"))
    ax.set_title(heb('מטלה 5ב (חלופה שנפסלה): מפה דו-משתנית 3×3 (צפיפות עסקים × כיסוי תח"צ — צבע אינטגרלי)'),
                 fontsize=10.5, fontweight="bold", pad=12)
    ax.grid(color="#f1f5f9")

    inset = fig.add_axes([0.14, 0.68, 0.16, 0.16])
    for row in range(3):
        for col in range(3):
            inset.add_patch(mpatches.Rectangle((col, row), 1, 1, facecolor=BIV[row][col], edgecolor="white", linewidth=1))
    inset.set_xlim(0, 3)
    inset.set_ylim(0, 3)
    inset.set_xticks([0.5, 1.5, 2.5])
    inset.set_xticklabels([heb("נמוך"), heb("בינוני"), heb("גבוה")], fontsize=7)
    inset.set_yticks([0.5, 1.5, 2.5])
    inset.set_yticklabels([heb("נמוך"), heb("בינוני"), heb("גבוה")], fontsize=7)
    inset.set_xlabel(heb("צפיפות עסקים →"), fontsize=7.5, fontweight="bold")
    inset.set_ylabel(heb('כיסוי תח"צ →'), fontsize=7.5, fontweight="bold")
    inset.set_title(heb("מקרא 3×3"), fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_5B_alt.png"), dpi=200)
    plt.close()


def main():
    out_dir = "viz_outputs"
    os.makedirs(out_dir, exist_ok=True)
    data, df, cats = load_data()
    city_stats = data["city_stats"]

    print("Generating all 10 visualizations from real data...")
    plot_1a(df, out_dir)
    plot_1b(df, out_dir)
    plot_2a(df, city_stats, out_dir)
    plot_2b(df, out_dir)
    plot_3a(df, city_stats, out_dir)
    plot_3b(df, city_stats, out_dir)
    plot_4a(cats, out_dir)
    plot_4b(out_dir)
    plot_5a(df, out_dir)
    plot_5b(df, out_dir)
    print(f"Done! All 10 figures saved cleanly to ./{out_dir}/")


if __name__ == "__main__":
    main()
