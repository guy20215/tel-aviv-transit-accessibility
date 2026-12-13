# -*- coding: utf-8 -*-
"""
preprocess_data.py
עיבוד מוקדם (Pre-processing) מלא לדאשבורד הנגישות לתחבורה ציבורית בתל אביב-יפו
=============================================================================
משלב את:
  1. מפקד האוכלוסין 2022 (מפקד אוכלוסין.xlsx) - 57 יחידות מפקד
  2. תוצאות מודל הנגישות המשוקלל (access_scores) מתוך מחברת הניתוח (GTFS + GIS 511/512/611)
  3. ספירת תחנות אוטובוס ורכבת/רק"ל לשכונה (BusStops_Count_per_Nieghborhood_CSV.csv, Train Stations Count...)
  4. מאגר 39,401 בתי העסק (Business_TLV_csv.csv) ו-1,279 תחנות האוטובוס (Bus_Stops_TLV.csv)
     לחישוב מרחק אווירי מדויק לתחנה הקרובה וכמות תחנות ברדיוס 400 מ' באמצעות cKDTree.

פלט:
  - neighborhoods_summary.csv : טבלה מאוחדת של 57 השכונות עם כל המדדים
  - dashboard_data.json       : קובץ JSON מובנה ומותאם לדאשבורד הווב (index.html)
"""

import json
import os
import re
from io import StringIO

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

# ------------------------------------------------------------------------------
# קואורדינטות מרכזי שכונות תל אביב-יפו (WGS84) וחלוקה ל-5 אזורים גיאוגרפיים
# ------------------------------------------------------------------------------
NBHD_GEO = {
    'גלילות, צוקי אביב ואזור שדה דב': (32.1260, 34.7910, 'צפון עבר הירקון'),
    'נופי ים': (32.1180, 34.7835, 'צפון עבר הירקון'),
    "תוכנית ל'": (32.1095, 34.7870, 'צפון עבר הירקון'),
    'כוכב הצפון': (32.1030, 34.7875, 'צפון עבר הירקון'),
    "רמת אביב ג'": (32.1265, 34.8035, 'צפון עבר הירקון'),
    'אפקה': (32.1220, 34.8105, 'צפון עבר הירקון'),
    'נוה אביבים וסביבתה': (32.1170, 34.7985, 'צפון עבר הירקון'),
    'רמת אביב (ואוניברסיטת תל-אביב)': (32.1125, 34.8005, 'צפון עבר הירקון'),
    'תל ברוך צפון, תך ברוך ומעוז אביב': (32.1210, 34.8220, 'צפון עבר הירקון'),
    "נאות אפקה ב'": (32.1195, 34.8265, 'צפון עבר הירקון'),
    "נאות אפקה א'": (32.1145, 34.8205, 'צפון עבר הירקון'),
    'הדר יוסף': (32.1100, 34.8190, 'צפון עבר הירקון'),
    'המשתלה (וקריית שאול)': (32.1310, 34.8325, 'צפון עבר הירקון'),
    'גני צהלה ורמות צהלה': (32.1255, 34.8340, 'צפון עבר הירקון'),
    'צהלה': (32.1235, 34.8390, 'צפון עבר הירקון'),
    'נוה שרת': (32.1170, 34.8445, 'צפון עבר הירקון'),
    'רביבים': (32.1155, 34.8315, 'צפון עבר הירקון'),
    'נוה דן': (32.1110, 34.8315, 'צפון עבר הירקון'),
    'רמת החי"ל (ועתידים)': (32.1105, 34.8415, 'צפון עבר הירקון'),
    'הצפון הישן -החלק הצפוני (ונמל תל-אביב)': (32.0925, 34.7775, 'מרכז העיר'),
    'הצפון הישן - החלק הדרומי': (32.0805, 34.7745, 'מרכז העיר'),
    'בבלי': (32.0940, 34.7935, 'מרכז העיר'),
    'הצפון החדש - החלק הצפוני': (32.0910, 34.7855, 'מרכז העיר'),
    'הצפון החדש - סביבת ככר המדינה': (32.0865, 34.7895, 'מרכז העיר'),
    'הצפון החדש - החלק הדרומי': (32.0785, 34.7860, 'מרכז העיר'),
    'צמרות איילון': (32.0840, 34.7960, 'מרכז העיר'),
    'לב תל-אביב': (32.0695, 34.7740, 'מרכז העיר'),
    'כרם התימנים': (32.0680, 34.7665, 'מרכז העיר'),
    'נוה צדק': (32.0605, 34.7655, 'מרכז העיר'),
    'גני שרונה': (32.0725, 34.7875, 'מרכז העיר'),
    'מונטיפיורי': (32.0695, 34.7905, 'מרכז העיר'),
    'צפון יפו, יפו העתיקה ונמל יפו': (32.0545, 34.7565, 'יפו'),
    'גבעת הרצל, אזור המלאכה יפו': (32.0510, 34.7675, 'דרום העיר'),
    "עג'מי וגבעת העלייה": (32.0445, 34.7505, 'יפו'),
    'צהלון ושיכוני חיסכון': (32.0455, 34.7580, 'יפו'),
    "יפו ג' ונוה גולן": (32.0375, 34.7535, 'יפו'),
    'מכללת יפו-תל-אביב ודקר': (32.0435, 34.7625, 'יפו'),
    "יפו ד' (גבעת התמרים)": (32.0355, 34.7605, 'יפו'),
    "תל-כביר-נוה עופר, יפו ב'": (32.0425, 34.7685, 'דרום העיר'),
    'אזור תעסוקה צומת חולון': (32.0365, 34.7730, 'דרום העיר'),
    'פלורנטין': (32.0565, 34.7705, 'דרום העיר'),
    'נוה שאנן': (32.0575, 34.7795, 'דרום העיר'),
    'שפירא': (32.0525, 34.7790, 'דרום העיר'),
    'פקרית השלום (ופארק החורשות)': (32.0465, 34.7790, 'דרום העיר'),
    'נחלת יצחק': (32.0750, 34.7985, 'מזרח העיר'),
    'ביצרון ורמת ישראל': (32.0680, 34.7995, 'מזרח העיר'),
    'תל-חיים': (32.0620, 34.8050, 'מזרח העיר'),
    'רמת הטייסים (ואורות)': (32.0605, 34.8125, 'מזרח העיר'),
    'יד אליהו': (32.0600, 34.7970, 'מזרח העיר'),
    'התקווה': (32.0535, 34.7905, 'דרום העיר'),
    'עזרא והארגזים (ופארק דרום)': (32.0470, 34.7930, 'דרום העיר'),
    'לבנה וידידיה': (32.0510, 34.7980, 'מזרח העיר'),
    'כפיר': (32.0490, 34.8055, 'מזרח העיר'),
    'נוה ברבור, כפר שלם מערב': (32.0545, 34.8035, 'מזרח העיר'),
    'נוה אליעזר וכפר שלם מזרח': (32.0510, 34.8125, 'מזרח העיר'),
    'נוה חן': (32.0560, 34.8095, 'מזרח העיר'),
    'ניר אביב': (32.0570, 34.8135, 'מזרח העיר'),
}

HITECH_CATS = {
    '"משרד לתכנון, הנדסה ונדל"ן"',
    'משרד לשירותים פיננסים',
    'בתי תוכנה',
    'משרד מחשוב וטכנולוגיה',
}

NON_WORKPLACE = {
    'חדר טרנספורמציה', 'חניונים במבנה ללא תשלום', 'חנות סגורה',
    'בתי כנסת', 'מתקן תקשורת', 'חניון בתשלום'
}


def norm_gis(s):
    return re.sub(r"[\s\-'\"]+", "", str(s)).strip()


def map_sector(cat):
    c = str(cat)
    if c in HITECH_CATS:
        return 'הייטק, פיננסים והנדסה'
    if c in NON_WORKPLACE or 'חניון' in c or 'טרנספורמציה' in c or 'סגור' in c:
        return 'תשתיות / לא עסק פעיל'
    if 'משרד' in c or 'עורכי דין' in c or 'ראיית חשבון' in c:
        return 'משרדים ושירותים מקצועיים'
    if 'מסעדות' in c or 'קפה' in c or 'מזון' in c or 'מאפיה' in c or 'בר' in c or 'אוכל' in c:
        return 'מסעדנות, קפה ומזון'
    if 'תעשייה' in c or 'מלאכה' in c or 'מוסך' in c or 'מחסן' in c or 'מחסנים' in c or 'נגריה' in c:
        return 'תעשייה, מלאכה ולוגיסטיקה'
    if 'מרפאה' in c or 'רפוא' in c or 'בית מרקחת' in c or 'בריאות' in c or 'קופת חולים' in c:
        return 'בריאות ורפואה'
    if 'בתי ספר' in c or 'גן ילדים' in c or 'חינוך' in c or 'מכללה' in c or 'אוניברסיטה' in c or 'מעון' in c:
        return 'חינוך והשכלה'
    if 'מסחר' in c or 'חנות' in c or 'ביגוד' in c or 'תכשיטים' in c or 'סופרמרקט' in c:
        return 'מסחר וקמעונאות'
    if 'אמן' in c or 'גלריה' in c or 'סטודיו' in c or 'תרבות' in c or 'כושר' in c or 'ספורט' in c:
        return 'תרבות, אמנות וספורט'
    if 'מספרה' in c or 'יופי' in c or 'שרותים' in c or 'שירותים' in c:
        return 'שירותים אישיים וכלליים'
    return 'אחר'


def extract_access_scores_from_notebook(nb_path):
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    html_tbl = ''.join(nb['cells'][7]['outputs'][1]['data']['text/html'])
    df = pd.read_html(StringIO(html_tbl))[0]
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    df['nameSchuna'] = df['nameSchuna'].astype(str).str.strip()
    df['shchuna'] = df['shchuna'].astype(str).str.strip()
    return df


def main():
    # 1. Accessibility model results (exact values from Block 1+2 run)
    df_acc = extract_access_scores_from_notebook('ניתוח_מפקד_אוכלוסין_פרויקט_ויזואליזציה_כולל_מדד.ipynb')

    # 2. Census 2022
    df_raw = pd.read_excel('מפקד אוכלוסין.xlsx', header=None)
    en_idx = next(i for i, r in df_raw.iterrows() if 'shchuna' in [str(v).strip() for v in r.values])
    df_c = df_raw.iloc[en_idx + 1:].copy()
    df_c.columns = [str(c).strip() for c in df_raw.iloc[en_idx].values]
    df_c = df_c[(df_c['shchuna'] != 'סה"כ') & (df_c['nameSchuna'].notna())].copy().reset_index(drop=True)
    df_c['nameSchuna'] = df_c['nameSchuna'].astype(str).str.strip()
    df_c['shchuna'] = df_c['shchuna'].astype(str).str.strip()

    transport_cols = [
        'CarDrvr_pcnt', 'CarPsngr_pcnt', 'Bus_pcnt', 'Bicycle_pcnt',
        'Shuttle_pcnt', 'Taxi_pcnt', 'Train_pcnt', 'WorkPlace_pcnt',
        'Motorcycle_pcnt', 'OnFoot_pcnt', 'OtherVehicle_pcnt'
    ]
    for col in transport_cols:
        df_c[col] = pd.to_numeric(df_c[col], errors='coerce').fillna(0.0)

    df_c['Car_Private_pcnt'] = (df_c['CarDrvr_pcnt'] + df_c['CarPsngr_pcnt']).round(1)
    df_c['PT_Public_pcnt'] = (df_c['Bus_pcnt'] + df_c['Train_pcnt'] + df_c['Shuttle_pcnt']).round(1)
    df_c['Active_Micro_pcnt'] = (df_c['Bicycle_pcnt'] + df_c['OnFoot_pcnt']).round(1)
    df_c['Other_Transport_pcnt'] = (
        df_c['Motorcycle_pcnt'] + df_c['Taxi_pcnt'] + df_c['WorkPlace_pcnt'] + df_c['OtherVehicle_pcnt']
    ).round(1)

    def main_profile(r):
        vals = {
            'תחבורה ציבורית': r['PT_Public_pcnt'],
            'הליכה ואופניים': r['Active_Micro_pcnt'],
            'רכב פרטי': r['Car_Private_pcnt'],
            'אחר': r['Other_Transport_pcnt'],
        }
        return max(vals, key=vals.get)

    df_c['Main_Transport_Profile'] = df_c.apply(main_profile, axis=1)

    num_cols = [
        'pop_approx', 'age_median', 'WrkY_pcnt',
        'employeesAnnual_medWage', 'SelfEmployedAnnual_medWage',
        'Empl_pcnt', 'SelfEmpl_pcnt', 'Occup1_pcnt', 'Occup2_pcnt', 'HousingDens_avg',
        'Acadm1Cert_pcnt', 'Acadm2Cert_pcnt',
        'walk5_pcnt', 'see5_pcnt', 'hear5_pcnt', 'dress5_pcnt', 'remember5_pcnt'
    ]
    for col in num_cols:
        df_c[col] = pd.to_numeric(df_c[col], errors='coerce')

    total_emp = df_c['Empl_pcnt'].fillna(0) + df_c['SelfEmpl_pcnt'].fillna(0)
    df_c['weighted_median_wage'] = (
        (df_c['employeesAnnual_medWage'].fillna(0) * df_c['Empl_pcnt'].fillna(0) +
         df_c['SelfEmployedAnnual_medWage'].fillna(0) * df_c['SelfEmpl_pcnt'].fillna(0))
        / total_emp.replace(0, 1)
    ).round(0)
    df_c['monthly_median_wage'] = (df_c['weighted_median_wage'] / 12.0).round(0)

    df_c['high_status_occup_pcnt'] = (df_c['Occup1_pcnt'].fillna(0) + df_c['Occup2_pcnt'].fillna(0)).round(1)
    df_c['academic_pcnt'] = (df_c['Acadm1Cert_pcnt'].fillna(0) + df_c['Acadm2Cert_pcnt'].fillna(0)).round(1)

    z_w = (df_c['weighted_median_wage'] - df_c['weighted_median_wage'].mean()) / df_c['weighted_median_wage'].std()
    z_o = (df_c['high_status_occup_pcnt'] - df_c['high_status_occup_pcnt'].mean()) / df_c['high_status_occup_pcnt'].std()
    hd_fill = df_c['HousingDens_avg'].fillna(df_c['HousingDens_avg'].mean())
    z_d = -1 * ((hd_fill - hd_fill.mean()) / hd_fill.std())
    df_c['socio_economic_score'] = ((z_w + z_o + z_d) / 3.0).round(3)
    df_c['living_standard'] = pd.qcut(df_c['socio_economic_score'], q=3, labels=['נמוכה', 'בינונית', 'גבוהה']).astype(str)
    df_c['walk_see_pcnt'] = (df_c['walk5_pcnt'].fillna(0) + df_c['see5_pcnt'].fillna(0)).round(2)

    # 3. Bus stops & Train/LRT stations per neighborhood
    df_train_map = pd.read_csv('Train Stations Count per Neighborhood csv.csv')
    df_train_map.columns = df_train_map.columns.str.strip()
    df_train_map['Census_Unit'] = df_train_map['Census_Unit'].astype(str).str.strip()

    df_bus_cnt = pd.read_csv('BusStops_Count_per_Nieghborhood_CSV.csv')
    bus_lookup = {norm_gis(r['shemshchun']): int(r['BusStops_Count']) for _, r in df_bus_cnt.iterrows()}

    gis_bus = {}
    for _, r in df_train_map.iterrows():
        total_b = 0
        for p in str(r['GIS_Neighborhoods']).split('|'):
            k = norm_gis(p)
            if k in bus_lookup:
                total_b += bus_lookup[k]
            else:
                matches = [v for kk, v in bus_lookup.items() if k in kk or kk in k]
                if matches:
                    total_b += matches[0]
        gis_bus[r['Census_Unit']] = total_b

    df_train_map['bus_stops_count'] = df_train_map['Census_Unit'].map(gis_bus)
    df_train_map['area_km2'] = (df_train_map['ShapeArea_m2'] / 1e6).round(3)

    # 4. Spatial analysis of 39,401 businesses vs 1,279 bus stops
    df_stops = pd.read_csv('Bus_Stops_TLV.csv')
    df_biz = pd.read_csv('Business_TLV_csv.csv')

    LAT_M = 110889.0
    LON_M = 111320.0 * np.cos(np.radians(32.08))

    stop_xy = np.column_stack([df_stops['stop_lat'].values * LAT_M, df_stops['stop_lon'].values * LON_M])
    biz_xy = np.column_stack([df_biz['מרכז Lat'].values * LAT_M, df_biz['מרכז Lon'].values * LON_M])

    tree_stops = cKDTree(stop_xy)
    dists, idxs = tree_stops.query(biz_xy, k=1)
    counts_400 = tree_stops.query_ball_point(biz_xy, r=400.0, return_length=True)

    df_biz['nearest_stop_m'] = np.round(dists, 1)
    df_biz['stops_400m'] = counts_400
    df_biz['nearest_stop_name'] = df_stops['stop_name'].values[idxs]
    df_biz['is_hitech'] = df_biz['שימוש'].isin(HITECH_CATS)
    df_biz['sector'] = df_biz['שימוש'].apply(map_sector)

    # Assign each business to nearest neighborhood centroid
    nbhd_names = list(NBHD_GEO.keys())
    nbhd_xy = np.array([[NBHD_GEO[n][0] * LAT_M, NBHD_GEO[n][1] * LON_M] for n in nbhd_names])
    tree_nbhd = cKDTree(nbhd_xy)
    _, nbhd_idx = tree_nbhd.query(biz_xy, k=1)
    df_biz['neighborhood'] = [nbhd_names[i] for i in nbhd_idx]
    df_biz['geo_zone'] = [NBHD_GEO[n][2] for n in df_biz['neighborhood']]

    # Active workplaces (excluding infrastructure/closed shops)
    df_work = df_biz[df_biz['sector'] != 'תשתיות / לא עסק פעיל'].copy()

    # Aggregate businesses per neighborhood
    biz_nbhd = df_biz.groupby('neighborhood').agg(
        total_businesses=('זיהוי', 'count'),
        active_workplaces=('sector', lambda s: (s != 'תשתיות / לא עסק פעיל').sum()),
        hitech_count=('is_hitech', 'sum'),
        biz_median_dist_m=('nearest_stop_m', 'median'),
        biz_mean_stops_400m=('stops_400m', 'mean'),
        accessible_workplaces=('nearest_stop_m', lambda s: (s <= 150).sum()),
    ).reset_index()
    biz_nbhd['hitech_pcnt'] = (biz_nbhd['hitech_count'] / biz_nbhd['total_businesses'] * 100).round(1)
    biz_nbhd['biz_median_dist_m'] = biz_nbhd['biz_median_dist_m'].round(1)
    biz_nbhd['biz_mean_stops_400m'] = biz_nbhd['biz_mean_stops_400m'].round(1)

    # 5. Master neighborhood merge
    df_m = df_c[[
        'shchuna', 'nameSchuna', 'pop_approx', 'age_median', 'WrkY_pcnt',
        'weighted_median_wage', 'monthly_median_wage', 'high_status_occup_pcnt',
        'academic_pcnt', 'HousingDens_avg', 'socio_economic_score', 'living_standard',
        'Car_Private_pcnt', 'PT_Public_pcnt', 'Bus_pcnt', 'Train_pcnt',
        'Active_Micro_pcnt', 'Other_Transport_pcnt', 'Main_Transport_Profile',
        'walk5_pcnt', 'see5_pcnt', 'hear5_pcnt', 'dress5_pcnt', 'remember5_pcnt', 'walk_see_pcnt'
    ]].merge(
        df_acc[['nameSchuna', 'Access_Score', 'Access_Level', 'c_service', 'c_supply', 'c_cover', 'c_prox', 'c_lanes']],
        on='nameSchuna', how='left'
    ).merge(
        df_train_map[['Census_Unit', 'Train_Station_Count', 'bus_stops_count', 'area_km2']],
        left_on='nameSchuna', right_on='Census_Unit', how='left'
    ).merge(
        biz_nbhd, left_on='nameSchuna', right_on='neighborhood', how='left'
    ).drop(columns=['Census_Unit', 'neighborhood'])

    df_m['lat'] = df_m['nameSchuna'].map(lambda n: NBHD_GEO[n][0])
    df_m['lon'] = df_m['nameSchuna'].map(lambda n: NBHD_GEO[n][1])
    df_m['geo_zone'] = df_m['nameSchuna'].map(lambda n: NBHD_GEO[n][2])
    df_m['bus_stop_density'] = (df_m['bus_stops_count'] / df_m['area_km2']).round(1)
    df_m['biz_density'] = (df_m['total_businesses'].fillna(0) / df_m['area_km2']).round(1)
    df_m['Access_Level'] = df_m['Access_Level'].fillna('לא מדורגת')
    df_m['pop_approx'] = df_m['pop_approx'].round(0)

    # Save master CSV
    df_m.to_csv('neighborhoods_summary.csv', index=False, encoding='utf-8-sig')

    # 6. Business category accessibility distribution (top 15 employment categories)
    top_cats = [
        'מסחר בביגוד וטקסטיל', 'מסחר קמעוני כללי', 'משרד עורכי דין',
        'בתי קפה ומסעדות', 'בתי תוכנה', 'משרד לשירותים פיננסים',
        '"משרד לתכנון, הנדסה ונדל"ן"', 'חדר עבודה של אמן', 'משרד מחשוב וטכנולוגיה',
        'מחסנים כלליים', 'משרדים', 'מרפאה פרטית',
        'תעשייה ומלאכה', 'בתי ספר בפיקוח', 'מוסך'
    ]
    cat_rows = []
    for cat in top_cats:
        sub = df_biz[df_biz['שימוש'] == cat]
        d = sub['nearest_stop_m'].values
        s4 = sub['stops_400m'].values
        cat_rows.append({
            'category': cat.replace('"', ''),
            'sector': map_sector(cat),
            'count': int(len(sub)),
            'p10': round(float(np.percentile(d, 10)), 1),
            'p25': round(float(np.percentile(d, 25)), 1),
            'median': round(float(np.median(d)), 1),
            'mean': round(float(np.mean(d)), 1),
            'p75': round(float(np.percentile(d, 75)), 1),
            'p90': round(float(np.percentile(d, 90)), 1),
            'pct_150m': round(float((d <= 150).mean() * 100), 1),
            'mean_stops_400m': round(float(np.mean(s4)), 1),
            'median_stops_400m': round(float(np.median(s4)), 1),
        })
    cat_rows.sort(key=lambda x: x['median'])

    # 7. Accessible Employment Hubs (Street + Neighborhood + Sector clusters for Task 4b)
    acc_lookup = df_m.set_index('nameSchuna')[['Access_Score', 'Access_Level', 'geo_zone']].to_dict('index')
    df_work['street_clean'] = df_work['שם רחוב'].astype(str).str.strip()
    hubs_grp = df_work[df_work['street_clean'].str.len() > 1].groupby(
        ['neighborhood', 'street_clean', 'sector']
    ).agg(
        biz_count=('זיהוי', 'count'),
        avg_dist_m=('nearest_stop_m', 'mean'),
        median_dist_m=('nearest_stop_m', 'median'),
        avg_stops_400m=('stops_400m', 'mean'),
        pct_under_150m=('nearest_stop_m', lambda s: (s <= 150).mean() * 100),
        nearest_stop=('nearest_stop_name', lambda s: s.mode().iloc[0] if len(s.mode()) else ''),
    ).reset_index()

    # Keep substantial hubs (>= 8 businesses on same street & sector)
    hubs_grp = hubs_grp[hubs_grp['biz_count'] >= 8].copy()
    hub_records = []
    for _, r in hubs_grp.iterrows():
        ninfo = acc_lookup.get(r['neighborhood'], {})
        sc = ninfo.get('Access_Score')
        if pd.isna(sc):
            continue
        hub_records.append({
            'neighborhood': r['neighborhood'],
            'geo_zone': ninfo.get('geo_zone', ''),
            'access_score': round(float(sc), 1),
            'access_level': ninfo.get('Access_Level', ''),
            'street': r['street_clean'],
            'sector': r['sector'],
            'biz_count': int(r['biz_count']),
            'avg_dist_m': round(float(r['avg_dist_m']), 1),
            'median_dist_m': round(float(r['median_dist_m']), 1),
            'avg_stops_400m': round(float(r['avg_stops_400m']), 1),
            'pct_under_150m': round(float(r['pct_under_150m']), 1),
            'nearest_stop': str(r['nearest_stop']),
        })
    hub_records.sort(key=lambda x: (-x['access_score'], x['avg_dist_m']))

    # 8. Bus stops sample/full coordinates for optional map overlay
    stops_light = [
        {'lat': round(float(r['stop_lat']), 5), 'lon': round(float(r['stop_lon']), 5), 'name': str(r['stop_name'])}
        for _, r in df_stops.iterrows()
    ]

    # 9. Clean JSON export (replace NaN with None)
    def clean_records(df_in):
        recs = df_in.to_dict(orient='records')
        out = []
        for rec in recs:
            c = {}
            for k, v in rec.items():
                if isinstance(v, (float, np.floating)) and np.isnan(v):
                    c[k] = None
                elif isinstance(v, (np.integer,)):
                    c[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    c[k] = float(v)
                else:
                    c[k] = v
            out.append(c)
        return out

    # City-wide medians/averages (for reference lines)
    ranked = df_m[df_m['Access_Score'].notna()]
    city_stats = {
        'n_neighborhoods': int(len(df_m)),
        'n_ranked': int(len(ranked)),
        'total_pop': int(df_m['pop_approx'].sum()),
        'total_businesses': int(len(df_biz)),
        'total_bus_stops': int(len(df_stops)),
        'median_access': round(float(ranked['Access_Score'].median()), 1),
        'mean_access': round(float(ranked['Access_Score'].mean()), 1),
        'median_wage': round(float(ranked['weighted_median_wage'].median()), 0),
        'median_walk_see': round(float(ranked['walk_see_pcnt'].median()), 2),
        'mean_disabilities': {
            'walk': round(float(ranked['walk5_pcnt'].mean()), 2),
            'see': round(float(ranked['see5_pcnt'].mean()), 2),
            'remember': round(float(ranked['remember5_pcnt'].mean()), 2),
            'dress': round(float(ranked['dress5_pcnt'].mean()), 2),
            'hear': round(float(ranked['hear5_pcnt'].mean()), 2),
        },
        'mean_components': {
            'c_service': round(float(ranked['c_service'].mean()), 1),
            'c_supply': round(float(ranked['c_supply'].mean()), 1),
            'c_cover': round(float(ranked['c_cover'].mean()), 1),
            'c_prox': round(float(ranked['c_prox'].mean()), 1),
            'c_lanes': round(float(ranked['c_lanes'].mean()), 1),
        },
        'mean_commute': {
            'car': round(float(ranked['Car_Private_pcnt'].mean()), 1),
            'pt': round(float(ranked['PT_Public_pcnt'].mean()), 1),
            'active': round(float(ranked['Active_Micro_pcnt'].mean()), 1),
            'other': round(float(ranked['Other_Transport_pcnt'].mean()), 1),
        }
    }

    payload = {
        'city_stats': city_stats,
        'neighborhoods': clean_records(df_m),
        'business_categories': cat_rows,
        'workplace_hubs': hub_records[:350],
        'bus_stops': stops_light,
    }

    with open('dashboard_data.json', 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, separators=(',', ':'))

    print("SUCCESS! Generated:")
    print(f"  - neighborhoods_summary.csv ({len(df_m)} rows)")
    print(f"  - dashboard_data.json ({os.path.getsize('dashboard_data.json')/1024:.1f} KB)")
    print(f"  - workplace_hubs: {len(hub_records)} total, saved top 350")
    print("City stats:", json.dumps(city_stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
