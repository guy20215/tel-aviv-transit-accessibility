# -*- coding: utf-8 -*-
"""
generate_all_visualizations.py (v3)
===================================
קוד מלא להרצה על הנתונים האמיתיים (dashboard_data.json + Business_TLV_csv.csv)
המפיק את כל 10 הוויזואליזציות המעודכנות של הפרויקט (כולל 3 הרעיונות מהטבלה + החלופות):
  - 1A (נבחרה): דירוג שכונות משוקלל אינטראקטיבי (תרומת כל מדד בצבע, פרופיל תלוי תח"צ מול מאוזן)
  - 1B (נפסלה): גרף דירוג סטטי ללא אינטראקטיביות (משקלים שווים קבועים מראש)
  - 2A (נבחרה): השוואת המדדים שיצרנו — כחול (נגישות) מול ורוד (רמת חיים) + רביעי 4 הטיפוסים
  - 2B (נפסלה): מפת חום מדורגת 56×4 (Luminance בלבד)
  - 3A (נבחרה): השוואת נתונים "יבשים" בין קבוצות שכונות (הייטק וידע מול תעשייה ומפעלים + צפון מול דרום)
  - 3B (נפסלה): תרשים רדאר (Radar) להשוואת נתונים יבשים
  - 4A (נבחרה): רביעי סיכון למוגבלויות הליכה וראייה (Popout) + פרופיל 5 המוגבלויות
  - 4B (נפסלה): עמודות מוערמות 5-שכבות ממוינות לפי נגישות
  - 5A (נבחרה): התפלגות מרחק הליכה לתחנה לפי ענף עסקים (IQR Dumbbell ל-15 ענפים)
  - 5B (נפסלה): מפת 39,401 נקודות עסקים ב-9 צבעים (הדגמת Overplotting)
"""

import json, os, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings("ignore")

try:
    from bidi.algorithm import get_display as _bidi_display
    def heb(text):
        return _bidi_display(str(text))
except ImportError:
    _HEB_RE = re.compile(r"[\u0590-\u05FF]")
    _LTR_RUN = re.compile(r"[A-Za-z0-9_]+(?:[.,:%₪/+\-–=×<>]+[A-Za-z0-9_]*)*")
    _PAIR_SWAP = str.maketrans("()[]{}", ")(][}{")

    def _reverse_rtl_line(line):
        parts, pos = [], 0
        for m in _LTR_RUN.finditer(line):
            if m.start() > pos:
                parts.append(line[pos:m.start()][::-1].translate(_PAIR_SWAP))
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
    "מרכז העיר": "#2563eb",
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
    if c in HITECH_CATS: return "הייטק, פיננסים והנדסה"
    if "משרד" in c or "עורכי דין" in c: return "משרדים ושירותים מקצועיים"
    if any(k in c for k in ["מסעדות", "קפה", "מזון", "מאפיה"]): return "מסעדנות, קפה ומזון"
    if any(k in c for k in ["תעשייה", "תעשית", "מלאכה", "מוסך", "מחסנים", "נגרות", "דפוס"]): return "תעשייה, מלאכה ולוגיסטיקה"
    if any(k in c for k in ["מרפאה", "רפוא", "בריאות"]): return "בריאות ורפואה"
    if any(k in c for k in ["בתי ספר", "חינוך", "מכללה"]): return "חינוך והשכלה"
    if any(k in c for k in ["מסחר", "חנות", "ביגוד", "תכשיטים"]): return "מסחר וקמעונאות"
    if any(k in c for k in ["אמן", "גלריה", "כושר", "ספורט"]): return "תרבות, אמנות וספורט"
    return "אחר"

def load_data():
    with open("dashboard_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data["neighborhoods"])
    df_ranked = df[df["Access_Score"].notna()].copy().reset_index(drop=True)
    cats = pd.DataFrame(data["business_categories"])
    return data, df_ranked, cats

# ------------------------------------------------------------------------------
# 1A (נבחרה): דירוג שכונות משוקלל אינטראקטיבי — השוואת 2 פרופילי העדפה אישיים
# ------------------------------------------------------------------------------
def plot_1a(df, out_dir):
    profiles = [
        ("פרופיל א': תלוי תח\"צ (50% נגישות, 30% ללא רכב, 10% תעסוקה)",
         [("norm_access", 0.50, "נגישות תח\"צ", "#2563eb"),
          ("norm_noncar", 0.30, "ללא רכב", "#d97706"),
          ("norm_employment", 0.10, "תעסוקה", "#0f766e"),
          ("norm_living", 0.05, "רמת חיים", "#db2777"),
          ("norm_hitech", 0.05, "הייטק", "#7c3aed")]),
        ("פרופיל ב': רמת חיים ואקדמאים (45% רמת חיים, 20% אקדמאים, 15% נגישות)",
         [("norm_living", 0.45, "רמת חיים", "#db2777"),
          ("norm_academic", 0.20, "אקדמאים", "#0284c7"),
          ("norm_access", 0.15, "נגישות תח\"צ", "#2563eb"),
          ("norm_employment", 0.15, "תעסוקה", "#0f766e"),
          ("norm_hitech", 0.05, "הייטק", "#7c3aed")]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.6))
    fig.suptitle(heb("מטלה 1א (נבחרה): דירוג שכונות אינטראקטיבי במשקלים אישיים — כיצד שינוי העדפות הופך את הדירוג"),
                 fontsize=13, fontweight="bold", y=0.98)

    for ax, (title, weights) in zip(axes, profiles):
        d = df.copy()
        d["sc"] = sum(d[col].fillna(0) * w for col, w, _, _ in weights)
        top = d.sort_values("sc", ascending=False).head(18).reset_index(drop=True)
        y = np.arange(len(top))
        left = np.zeros(len(top))
        for col, w, lbl, clr in weights:
            vals = top[col].fillna(0).values * w
            ax.barh(y, vals, left=left, height=0.7, color=clr, alpha=0.9, label=heb(f"{lbl} ({int(w*100)}%)"))
            left += vals
        for i, v in enumerate(top["sc"]):
            ax.text(v + 1.0, i, f"{v:.1f}", va="center", fontsize=8.2, fontweight="bold", color="#0f172a")
        ax.set_yticks(y)
        ax.set_yticklabels([heb(f"{i+1}. {r['nameSchuna']}") for i, r in top.iterrows()], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xlabel(heb("ציון התאמה משוקלל (0-100)"))
        ax.set_title(heb(title), fontsize=10, fontweight="bold", pad=10)
        ax.grid(axis="x", color="#f1f5f9")
        ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(out_dir, "viz_1A_weighted_ranker_chosen.png"), dpi=200)
    plt.close()

# ------------------------------------------------------------------------------
# 1B (נפסלה): גרף סטטי ללא אינטראקטיביות (משקלים שווים קבועים מראש)
# ------------------------------------------------------------------------------
def plot_1b(df, out_dir):
    d = df.copy()
    cols = ["norm_access", "norm_living", "norm_employment", "norm_noncar", "norm_hitech", "norm_academic"]
    d["eq"] = d[cols].mean(axis=1)
    top = d.sort_values("eq", ascending=False).head(25).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    y = np.arange(len(top))
    ax.barh(y, top["eq"], height=0.68, color="#94a3b8", edgecolor="#64748b", linewidth=0.6)
    for i, v in enumerate(top["eq"]):
        ax.text(v + 0.9, i, f"{v:.1f}", va="center", fontsize=8.2, color="#334155")
    ax.set_yticks(y)
    ax.set_yticklabels([heb(f"{i+1}. {r['nameSchuna']}") for i, r in top.iterrows()], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(heb("ציון ממוצע קבוע יחיד (משקלים שווים מראש — ללא אפשרות שינוי)"))
    ax.set_title(heb("מטלה 1ב (חלופה שנפסלה): דירוג סטטי בלי אינטראקטיביות — אינו מתאים כי לכל אדם העדפות שונות"),
                 fontsize=11, fontweight="bold", pad=12)
    ax.grid(axis="x", color="#f1f5f9")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_1B_static_ranker_alt.png"), dpi=200)
    plt.close()

# ------------------------------------------------------------------------------
# 2A (נבחרה): השוואת המדדים שיצרנו — כחול (נגישות) מול ורוד (רמת חיים)
# ------------------------------------------------------------------------------
def plot_2a(df, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 8.4), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.suptitle(heb('מטלה 2א (נבחרה): השוואת המדדים שיצרנו — כחול (נגישות תח"צ) מול ורוד (רמת חיים)'),
                 fontsize=13, fontweight="bold", y=0.98)

    # Left: Dumbbell sorted by Blue-Pink Gap (top 14 positive & top 14 negative = 28 most contrasted)
    dfs = df.sort_values("gap_blue_pink", ascending=False).reset_index(drop=True)
    y = np.arange(len(dfs))
    ax1.hlines(y, dfs["norm_access"], dfs["norm_living"], color="#cbd5e1", linewidth=2.0, zorder=1)
    ax1.scatter(dfs["norm_access"], y, color="#2563eb", s=34, zorder=3, label=heb('כחול: מדד נגישות תח"צ (0-100)'))
    ax1.scatter(dfs["norm_living"], y, color="#db2777", marker="D", s=30, zorder=3, label=heb("ורוד: מדד רמת חיים שיצרנו (0-100)"))
    ax1.set_yticks(y)
    ax1.set_yticklabels([heb(n) for n in dfs["nameSchuna"]], fontsize=6.8)
    ax1.invert_yaxis()
    ax1.set_xlim(-3, 105)
    ax1.set_xlabel(heb("ציון מדד מנורמל (0-100)"))
    ax1.set_title(heb("פער כחול/ורוד בכל 56 השכונות (ממוין לפי גודל הפער)"), fontsize=10.5)
    ax1.grid(axis="x", color="#f1f5f9")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.125), ncol=2, fontsize=8.5)

    # Right: 4-Quadrant Blue vs Pink Scatter
    for z, col in ZONE_COLORS.items():
        g = df[df["geo_zone"] == z]
        sz = 40 + 220 * (g["pop_approx"] / df["pop_approx"].max())
        ax2.scatter(g["norm_access"], g["norm_living"], s=sz, color=col, alpha=0.85, edgecolors="white", linewidth=0.9, label=heb(z))
    ax2.axvline(50, color="#94a3b8", linestyle="--", linewidth=1.2)
    ax2.axhline(50, color="#94a3b8", linestyle="--", linewidth=1.2)
    ax2.plot([0, 100], [0, 100], color="#cbd5e1", linestyle=":", linewidth=1.3)
    for name in ["גני שרונה", "מונטיפיורי", "רמת אביב ג'", "צהלה", "יפו ד' (גבעת התמרים)", "עזרא והארגזים (ופארק דרום)", "לבנה וידידיה"]:
        r = df[df["nameSchuna"] == name]
        if len(r):
            r = r.iloc[0]
            ax2.annotate(heb(name.split("(")[0].strip()), (r["norm_access"], r["norm_living"]),
                         xytext=(4, 4), textcoords="offset points", fontsize=8, fontweight="bold")
    ax2.text(22, 98, heb("ורוד גבוה / כחול נמוך"), ha="center", fontsize=8.5, color="#be185d", fontweight="bold")
    ax2.text(78, 98, heb("גבוה בשניהם"), ha="center", fontsize=8.5, color="#166534", fontweight="bold")
    ax2.text(78, 3, heb("כחול גבוה / ורוד נמוך"), ha="center", fontsize=8.5, color="#1d4ed8", fontweight="bold")
    ax2.text(22, 3, heb("פער כפול (נמוך בשניהם)"), ha="center", fontsize=8.5, color="#991b1b", fontweight="bold")
    ax2.set_xlim(-3, 104)
    ax2.set_ylim(-3, 105)
    ax2.set_xlabel(heb('כחול: ציון נגישות תח"צ (0-100)'))
    ax2.set_ylabel(heb("ורוד: מדד רמת חיים שיצרנו (0-100)"))
    ax2.set_title(heb("מיפוי 4 טיפוסי שכונות (כחול מול ורוד)"), fontsize=10.5)
    ax2.grid(color="#f1f5f9")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.175), ncol=3, fontsize=8.2)

    plt.tight_layout(rect=[0, 0.07, 1, 0.94])
    plt.savefig(os.path.join(out_dir, "viz_2A_blue_pink_chosen.png"), dpi=200)
    plt.close()

# ------------------------------------------------------------------------------
# 2B (נפסלה): מפת חום Matrix Heatmap 56×4
# ------------------------------------------------------------------------------
def plot_2b(df, out_dir):
    dfs = df.sort_values("Access_Score", ascending=False).reset_index(drop=True)
    cols = ["norm_access", "norm_living", "norm_employment", "norm_noncar"]
    col_labels = [heb("נגישות (כחול)"), heb("רמת חיים (ורוד)"), heb("תעסוקה"), heb("ללא רכב")]
    mat = dfs[cols].values.astype(float) / 100.0

    fig, ax = plt.subplots(figsize=(9.2, 13.0))
    cmap = LinearSegmentedColormap.from_list("tlv_blue", ["#f8fafc", "#93c5fd", "#2563eb", "#1e3a8a"])
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(dfs)))
    ax.set_yticklabels([heb(n) for n in dfs["nameSchuna"]], fontsize=7.5)
    for i in range(len(dfs)):
        for j in range(len(cols)):
            v = dfs.loc[i, cols[j]]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.8, color="white" if mat[i, j] > 0.6 else "#0f172a")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    ax.set_title(heb("מטלה 2ב (חלופה שנפסלה): מפת חום 56×4 — קידוד כמותי בבהירות בלבד"), fontsize=12, fontweight="bold", pad=26)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_2B_heatmap_alt.png"), dpi=200)
    plt.close()

# ------------------------------------------------------------------------------
# 3A (נבחרה): השוואת נתונים "יבשים" בין קבוצות שכונות (הייטק מול מפעלים + צפון מול דרום)
# ------------------------------------------------------------------------------
def plot_3a(df, out_dir):
    g_ht = df[(df["hitech_pcnt"].fillna(0) >= 10) & (df["total_businesses"].fillna(0) >= 30)]
    g_ind = df[(df["industry_pcnt"].fillna(0) >= 12) & (df["hitech_pcnt"].fillna(0) < 10) & (df["total_businesses"].fillna(0) >= 100)]
    g_north = df[df["geo_zone"] == "צפון עבר הירקון"]
    g_south = df[df["geo_zone"].isin(["דרום העיר", "יפו"])]

    pct_keys = ["WrkY_pcnt", "academic_pcnt", "PT_Public_pcnt", "Active_Micro_pcnt", "walk5_pcnt", "hitech_pcnt", "industry_pcnt"]
    pct_lbls = [heb(s) for s in ["תעסוקה", "אקדמאים", 'שימוש תח"צ', "הליכה/אופניים", "קשיי הליכה", "% הייטק", "% תעשייה"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8))
    fig.suptitle(heb('מטלה 3א (נבחרה): השוואת נתונים "יבשים" בין קבוצות שכונות — השוואות מותנות'),
                 fontsize=13, fontweight="bold", y=0.98)

    x = np.arange(len(pct_keys))
    w = 0.36
    for ax, ga, gb, na, nb, title in [
        (ax1, g_ht, g_ind, f"שכונות הייטק וידע (n={len(g_ht)})", f"שכונות תעשייה ומפעלים (n={len(g_ind)})",
         "השוואה מותנית א': הייטק וידע מול תעשייה ומפעלים"),
        (ax2, g_north, g_south, f"צפון עבר הירקון (n={len(g_north)})", f"דרום העיר ויפו (n={len(g_south)})",
         "השוואה מותנית ב': צפון עבר הירקון מול דרום העיר ויפו"),
    ]:
        va = [ga[k].mean() for k in pct_keys]
        vb = [gb[k].mean() for k in pct_keys]
        ax.bar(x - w/2, va, width=w, color="#2563eb", label=heb(na))
        ax.bar(x + w/2, vb, width=w, color="#db2777", label=heb(nb))
        for i in range(len(pct_keys)):
            ax.text(x[i] - w/2, va[i] + 1.2, f"{va[i]:.0f}%", ha="center", fontsize=8, color="#1e3a8a", fontweight="bold")
            ax.text(x[i] + w/2, vb[i] + 1.2, f"{vb[i]:.0f}%", ha="center", fontsize=8, color="#9d174d", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(pct_lbls, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 95)
        ax.set_ylabel(heb("ממוצע קבוצה (%)"))
        ax.set_title(heb(title), fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="y", color="#f1f5f9")
        ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(out_dir, "viz_3A_raw_groups_chosen.png"), dpi=200)
    plt.close()

# ------------------------------------------------------------------------------
# 3B (נפסלה): תרשים רדאר להשוואת קבוצות
# ------------------------------------------------------------------------------
def plot_3b(df, out_dir):
    g_ht = df[(df["hitech_pcnt"].fillna(0) >= 10) & (df["total_businesses"].fillna(0) >= 30)]
    g_ind = df[(df["industry_pcnt"].fillna(0) >= 12) & (df["hitech_pcnt"].fillna(0) < 10) & (df["total_businesses"].fillna(0) >= 100)]
    keys = ["WrkY_pcnt", "academic_pcnt", "PT_Public_pcnt", "Active_Micro_pcnt", "walk5_pcnt", "hitech_pcnt", "industry_pcnt"]
    lbls = [heb(s) for s in ["תעסוקה", "אקדמאים", 'שימוש תח"צ', "הליכה/אופניים", "קשיי הליכה", "% הייטק", "% תעשייה"]]
    angles = np.linspace(0, 2 * np.pi, len(keys), endpoint=False).tolist()
    angles += angles[:1]
    va = [g_ht[k].mean() for k in keys]; va += va[:1]
    vb = [g_ind[k].mean() for k in keys]; vb += vb[:1]

    fig, ax = plt.subplots(figsize=(7.6, 6.8), subplot_kw=dict(polar=True))
    ax.plot(angles, va, color="#2563eb", linewidth=2.3, label=heb("הייטק וידע"))
    ax.fill(angles, va, color="#2563eb", alpha=0.18)
    ax.plot(angles, vb, color="#db2777", linewidth=2.3, label=heb("תעשייה ומפעלים"))
    ax.fill(angles, vb, color="#db2777", alpha=0.18)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(lbls, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 90)
    ax.set_title(heb("מטלה 3ב (חלופה שנפסלה): תרשים רדאר להשוואת נתונים יבשים (עיוות שטח)"),
                 fontsize=11.5, fontweight="bold", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_3B_radar_alt.png"), dpi=200)
    plt.close()

# ------------------------------------------------------------------------------
# 4A & 4B: Disabilities Quadrant vs Stacked Bar
# ------------------------------------------------------------------------------
def plot_4a(df, city_stats, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.suptitle(heb("מטלה 4א (נבחרה): רביעי סיכון (הליכה + ראייה מול נגישות) ופרופיל 5 המוגבלויות"),
                 fontsize=13, fontweight="bold", y=0.98)
    med_x = city_stats["median_access"]
    med_y = df["walk_see_pcnt"].median()
    prio = df[(df["Access_Score"] < med_x) & (df["walk_see_pcnt"] > med_y)]
    rest = df[~((df["Access_Score"] < med_x) & (df["walk_see_pcnt"] > med_y))]
    max_y = df["walk_see_pcnt"].max() * 1.15
    ax1.add_patch(mpatches.Rectangle((-2, med_y), med_x + 2, max_y - med_y, facecolor="#dc2626", alpha=0.08, zorder=0))
    ax1.axvline(med_x, color="#94a3b8", linestyle="--", linewidth=1.3)
    ax1.axhline(med_y, color="#94a3b8", linestyle="--", linewidth=1.3)
    ax1.scatter(rest["Access_Score"], rest["walk_see_pcnt"], s=35 + rest["Bus_pcnt"] * 5, color="#64748b", alpha=0.65, edgecolors="white", label=heb("שאר השכונות"))
    ax1.scatter(prio["Access_Score"], prio["walk_see_pcnt"], s=45 + prio["Bus_pcnt"] * 5.5, color="#dc2626", alpha=0.92, edgecolors="white", linewidth=1.1, label=heb(f"מוקד עדיפות Popout (n={len(prio)})"))
    for _, r in prio.sort_values("walk_see_pcnt", ascending=False).head(7).iterrows():
        ax1.annotate(heb(r["nameSchuna"].split(",")[0].split("(")[0].strip()), (r["Access_Score"], r["walk_see_pcnt"]),
                     xytext=(5, 4), textcoords="offset points", fontsize=8, color="#7f1d1d", fontweight="bold")
    ax1.set_xlim(-2, 103); ax1.set_ylim(0, max_y)
    ax1.set_xlabel(heb("ציון נגישות (Access_Score, 0-100)"))
    ax1.set_ylabel(heb("קשיי הליכה + קשיי ראייה (% מבני 5+)"))
    ax1.grid(color="#f1f5f9"); ax1.legend(loc="upper right", fontsize=8.5)

    d_keys = ["walk5_pcnt", "remember5_pcnt", "dress5_pcnt", "see5_pcnt", "hear5_pcnt"]
    c_keys = ["walk", "remember", "dress", "see", "hear"]
    d_labels = [heb(s) for s in ["קשיי הליכה", "קשיי זיכרון וריכוז", "קשיי לבוש ורחצה", "קשיי ראייה", "קשיי שמיעה"]]
    prio_means = [prio[k].mean() for k in d_keys]
    city_means = [city_stats["mean_disabilities"][k] for k in c_keys]
    yp = np.arange(len(d_keys))
    ax2.barh(yp, prio_means, height=0.55, color="#dc2626", alpha=0.85, label=heb("ממוצע מוקדי העדיפות"))
    ax2.scatter(city_means, yp, color="#0f172a", marker="D", s=70, zorder=5, label=heb("ממוצע תל אביב"))
    for i, val in enumerate(prio_means):
        ax2.text(val + 0.18, i, f"{val:.2f}%", va="center", fontsize=9, color="#7f1d1d", fontweight="bold")
    ax2.set_yticks(yp); ax2.set_yticklabels(d_labels, fontsize=9.5); ax2.invert_yaxis()
    ax2.set_xlim(0, max(prio_means) * 1.28); ax2.set_xlabel(heb("אחוז מבני 5 ומעלה (%)"))
    ax2.grid(axis="x", color="#f1f5f9"); ax2.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(out_dir, "viz_4A_disabilities_chosen.png"), dpi=200)
    plt.close()

def plot_4b(df, out_dir):
    dfs = df.dropna(subset=["walk5_pcnt", "see5_pcnt", "hear5_pcnt", "dress5_pcnt", "remember5_pcnt"]).sort_values("Access_Score").reset_index(drop=True)
    d_cols = ["walk5_pcnt", "remember5_pcnt", "dress5_pcnt", "see5_pcnt", "hear5_pcnt"]
    d_names = ["קשיי הליכה", "זיכרון וריכוז", "לבוש ורחצה", "קשיי ראייה", "קשיי שמיעה"]
    d_colors = ["#1d4ed8", "#0284c7", "#0f766e", "#d97706", "#dc2626"]
    fig, ax = plt.subplots(figsize=(15, 6.0))
    x = np.arange(len(dfs)); bottom = np.zeros(len(dfs))
    for col, nm, clr in zip(d_cols, d_names, d_colors):
        vals = dfs[col].values
        ax.bar(x, vals, bottom=bottom, width=0.78, color=clr, alpha=0.88, label=heb(nm))
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([heb(f"{r['nameSchuna'][:14]} ({r['Access_Score']:.0f})") for _, r in dfs.iterrows()], rotation=75, ha="right", fontsize=7.2)
    ax.set_ylabel(heb("סכום מצטבר של אחוזי 5 מוגבלויות (חופפות!)"))
    ax.set_title(heb("מטלה 4ב (חלופה שנפסלה): עמודות מוערמות 5-שכבות — חפיפת אחוזים ובסיס לא-מיושר"), fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="upper right", ncol=5, fontsize=8.5); ax.grid(axis="y", color="#f1f5f9")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_4B_stacked_disabilities_alt.png"), dpi=200)
    plt.close()

# ------------------------------------------------------------------------------
# 5A & 5B: Business Categories IQR vs Overplotted 39,401 Points Map
# ------------------------------------------------------------------------------
def plot_5a(cats, out_dir):
    cs = cats.sort_values("median", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 7.0))
    y = np.arange(len(cs))
    ax.hlines(y, cs["p10"], cs["p90"], color="#cbd5e1", linewidth=2.2, label=heb("טווח P10-P90"))
    ax.hlines(y, cs["p25"], cs["p75"], color="#60a5fa", linewidth=7.5, label=heb("טווח בין-רבעוני (P25-P75)"))
    ax.scatter(cs["median"], y, color="#2563eb", s=75, zorder=5, edgecolors="white", linewidth=1.2, label=heb("חציון מרחק (מ')"))
    for i, r in cs.iterrows():
        ax.text(r["p90"] + 3, i, f"{r['median']:.1f}m  ({r['pct_150m']:.0f}% <=150m | n={r['count']:,})", va="center", fontsize=8, color="#334155")
    ax.set_yticks(y); ax.set_yticklabels([heb(c) for c in cs["category"]], fontsize=9.5); ax.invert_yaxis()
    ax.set_xlim(0, 315)
    ax.set_xlabel(heb("מרחק הליכה לתחנת האוטובוס הקרובה (מטרים — נמוך = נגיש יותר)"))
    ax.set_title(heb("מטלה 5א (נבחרה): התפלגות מרחק הליכה לתחנה לפי ענף עסקים (39,401 עסקים)"), fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", color="#f1f5f9"); ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_5A_business_iqr_chosen.png"), dpi=200)
    plt.close()

def plot_5b(out_dir):
    fig, ax = plt.subplots(figsize=(8.2, 8.8))
    if os.path.exists("Business_TLV_csv.csv"):
        biz = pd.read_csv("Business_TLV_csv.csv", usecols=["שימוש", "מרכז Lon", "מרכז Lat"]).dropna()
        biz["sector"] = biz["שימוש"].apply(map_sector)
        sectors = ["מסחר וקמעונאות", "משרדים ושירותים מקצועיים", "מסעדנות, קפה ומזון", "הייטק, פיננסים והנדסה",
                   "תעשייה, מלאכה ולוגיסטיקה", "תרבות, אמנות וספורט", "בריאות ורפואה", "חינוך והשכלה", "אחר"]
        palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#17becf", "#999999"]
        for sec, col in zip(sectors, palette):
            sub = biz[biz["sector"] == sec]
            ax.scatter(sub["מרכז Lon"], sub["מרכז Lat"], s=2.2, alpha=0.35, color=col, label=heb(f"{sec} ({len(sub):,})"))
        n_txt = f"{len(biz):,}"
    else:
        n_txt = "0"
    ax.set_xlim(34.742, 34.855); ax.set_ylim(32.028, 32.145)
    ax.set_xlabel(heb("קו אורך (Longitude)")); ax.set_ylabel(heb("קו רוחב (Latitude)"))
    ax.set_title(heb(f"מטלה 5ב (חלופה שנפסלה): מפת {n_txt} נקודות עסקים (מדגים Overplotting)"), fontsize=10.5, fontweight="bold", pad=12)
    ax.legend(loc="upper left", markerscale=4, fontsize=7.8, frameon=True); ax.grid(color="#f1f5f9")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "viz_5B_overplotting_alt.png"), dpi=200)
    plt.close()

def main():
    out_dir = "viz_outputs_v3"
    os.makedirs(out_dir, exist_ok=True)
    data, df, cats = load_data()
    city_stats = data["city_stats"]
    plot_1a(df, out_dir)
    plot_1b(df, out_dir)
    plot_2a(df, out_dir)
    plot_2b(df, out_dir)
    plot_3a(df, out_dir)
    plot_3b(df, out_dir)
    plot_4a(df, city_stats, out_dir)
    plot_4b(df, out_dir)
    plot_5a(cats, out_dir)
    plot_5b(out_dir)
    print(f"All 10 v3 visualizations saved to ./{out_dir}/")

if __name__ == "__main__":
    main()
