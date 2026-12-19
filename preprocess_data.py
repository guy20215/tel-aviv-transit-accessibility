# -*- coding: utf-8 -*-
"""
preprocess_data.py (v5)
עיבוד מוקדם (Pre-processing) מלא לאתר הוויזואליזציה של תל אביב-יפו
==================================================================
כולל את כל 35,668 בתי העסק הפעילים (בכל רמות הנגישות: נמוכה, בינונית וגבוהה)
עם ציוני נגישות מלאים לצביעה לפי סקאלת אדום-לירוק (או סגול-לירוק לעיוורי צבעים),
ותמיכה אוטומטית בגבולות השכונות הרשמיים מ-GIS עיריית תל אביב (שכבה 511).
"""

import json
import re
import os
from io import StringIO

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree, Voronoi
import shapely
from shapely.geometry import Polygon, MultiPoint

GIS_LAYER_511_URL = (
    "https://gisn.tel-aviv.gov.il/arcgis/rest/services/IView2/MapServer/511/query"
    "?where=1%3D1&outFields=*&outSR=4326&f=geojson"
)
LOCAL_GIS_FILE = "tlv_neighborhoods.geojson"
MAPPING_FILE = "Train Stations Count per Neighborhood csv.csv"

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

BUSINESS_TAXONOMY = [
    {
        'id': 'food', 'label': 'מסעדות, קפה ומזון',
        'subcategories': [
            {'id': 'food_cafes', 'label': 'בתי קפה ומסעדות'},
            {'id': 'food_snacks', 'label': 'מזנונים, גלידריות ומיצים'},
            {'id': 'food_kiosks', 'label': 'קיוסקים'},
            {'id': 'food_groceries', 'label': 'סופרמרקטים, מכולות ומסחר במזון'},
            {'id': 'food_specialty', 'label': 'מאפיות, ירקות, דגים ואיטליזים'},
        ]
    },
    {
        'id': 'fashion', 'label': 'ביגוד, הלבשה והנעלה',
        'subcategories': [
            {'id': 'fashion_clothing', 'label': 'חנויות בגדים וטקסטיל'},
            {'id': 'fashion_shoes', 'label': 'חנויות הנעלה'},
            {'id': 'fashion_jewelry', 'label': 'תכשיטים, שעונים ותיקים'},
            {'id': 'fashion_optics', 'label': 'אופטיקה וקוסמטיקה'},
        ]
    },
    {
        'id': 'retail', 'label': 'מסחר וחנויות קמעונאות',
        'subcategories': [
            {'id': 'retail_general', 'label': 'מסחר קמעוני כללי ודוכנים'},
            {'id': 'retail_home', 'label': 'ריהוט, כל-בו לבית, אמנות ופרחים'},
            {'id': 'retail_tech', 'label': 'חשמל, מחשבים וטלפונים'},
            {'id': 'retail_books', 'label': 'ספרים, צעצועים, משרד ופנאי'},
            {'id': 'retail_auto', 'label': 'בניין, ציוד טכני וכלי תחבורה'},
        ]
    },
    {
        'id': 'offices', 'label': 'משרדים, הייטק ופיננסים',
        'subcategories': [
            {'id': 'offices_hitech', 'label': 'בתי תוכנה, מחשוב וטכנולוגיה'},
            {'id': 'offices_finance', 'label': 'פיננסים, בנקים וביטוח'},
            {'id': 'offices_law_eng', 'label': 'עריכת דין, הנדסה, תכנון ונדל"ן'},
            {'id': 'offices_general', 'label': 'משרדים כלליים, פרסום והשמה'},
        ]
    },
    {
        'id': 'health', 'label': 'בריאות ורפואה',
        'subcategories': [
            {'id': 'health_clinics', 'label': 'מרפאות פרטיות, קופות חולים ומעבדות'},
            {'id': 'health_dental', 'label': 'מרפאות שיניים ופארה-רפואי'},
            {'id': 'health_pharma', 'label': 'בתי מרקחת'},
            {'id': 'health_elderly', 'label': 'בתי אבות וסיעוד'},
        ]
    },
    {
        'id': 'leisure', 'label': 'תרבות, ספורט, בילוי ואירוח',
        'subcategories': [
            {'id': 'leisure_sport', 'label': 'מכוני כושר, ספורט ובריכות'},
            {'id': 'leisure_art', 'label': 'סטודיו לאמנות, אולפנים וצילום'},
            {'id': 'leisure_culture', 'label': 'תיאטרון, מוזיאונים, בילוי ואירועים'},
            {'id': 'leisure_hotels', 'label': 'מלונות ואירוח'},
        ]
    },
    {
        'id': 'services', 'label': 'שירותים אישיים וציבוריים',
        'subcategories': [
            {'id': 'services_beauty', 'label': 'מספרות ומכוני יופי'},
            {'id': 'services_general', 'label': 'שירותים כלליים, מכבסות ותיקונים'},
            {'id': 'services_public', 'label': 'מוסדות ציבור, עמותות ודת'},
        ]
    },
    {
        'id': 'industry', 'label': 'תעשייה, מלאכה ומוסכים',
        'subcategories': [
            {'id': 'industry_manuf', 'label': 'תעשייה, מלאכה, מתכת והלבשה'},
            {'id': 'industry_warehouses', 'label': 'מחסנים ולוגיסטיקה'},
            {'id': 'industry_wood_print', 'label': 'נגרות, מרפדיות ובתי דפוס'},
            {'id': 'industry_garages', 'label': 'מוסכים, תחנות דלק וצמיגים'},
        ]
    },
    {
        'id': 'education', 'label': 'חינוך והשכלה',
        'subcategories': [
            {'id': 'edu_schools', 'label': 'בתי ספר ומוסדות חינוך'},
            {'id': 'edu_kinder', 'label': 'גני ילדים'},
        ]
    },
]

NON_ACTIVE_KEYWORDS = [
    'חדר טרנספורמציה', 'חניונים', 'מגרש חניה', 'חנות סגורה', 'משרד סגור',
    'סגור', 'שטח קרקע', 'קרקע תפוסה', 'שטחים טכניים', 'מתקן תקשורת',
    'חניה', 'עמדת טעינה', 'מבנה עזר', 'מקלט'
]


def classify_business(raw_use):
    s = str(raw_use).strip().replace('"', '')
    if any(k in s for k in NON_ACTIVE_KEYWORDS):
        return None, None
    if any(k in s for k in ['בתי קפה', 'מסעדות', 'בר ', 'פאב']):
        return 'food', 'food_cafes'
    if any(k in s for k in ['מזנונים', 'גלידריה', 'מיצים']):
        return 'food', 'food_snacks'
    if 'קיוסק' in s:
        return 'food', 'food_kiosks'
    if any(k in s for k in ['סופר מרקט', 'מכולת', 'מסחר במזון', 'מרכול']):
        return 'food', 'food_groceries'
    if any(k in s for k in ['מאפה', 'פירות וירקות', 'דגים ואיטליזים', 'משקאות', 'אוכל']):
        return 'food', 'food_specialty'
    if any(k in s for k in ['ביגוד', 'טקסטיל', 'הלבשה']) and 'תעש' not in s:
        return 'fashion', 'fashion_clothing'
    if 'נעליים' in s and 'תעש' not in s:
        return 'fashion', 'fashion_shoes'
    if any(k in s for k in ['תכשיטים', 'שעונים', 'צורפים', 'תיקים ומזוודות']):
        return 'fashion', 'fashion_jewelry'
    if any(k in s for k in ['אופטיקה', 'קוסמטיקה']):
        return 'fashion', 'fashion_optics'
    if any(k in s for k in ['מסחר קמעוני', 'דוכנים', 'מפעל הפיס', 'עישון']):
        return 'retail', 'retail_general'
    if any(k in s for k in ['כל בו לבית', 'מסחר ברהיטים', 'שטיחים', 'דברי אומנות', 'פרחים']):
        return 'retail', 'retail_home'
    if any(k in s for k in ['מוצרי וצרכי חשמל', 'מחשבים וטלפונים']):
        return 'retail', 'retail_tech'
    if any(k in s for k in ['צעצועים', 'צורכי משרד', 'ספרים', 'צרכי פנאי', 'ציוד לילדים', 'בעלי חיים']):
        if 'מרפא' not in s:
            return 'retail', 'retail_books'
    if any(k in s for k in ['צרכי בניין', 'כלי תחבורה', 'חלקי חילוף']):
        return 'retail', 'retail_auto'
    if any(k in s for k in ['בתי תוכנה', 'מחשוב וטכנולוגיה']):
        return 'offices', 'offices_hitech'
    if any(k in s for k in ['פיננסים', 'בנק', 'ביטוח', 'השקעות', 'מט"ח', 'מטח']):
        return 'offices', 'offices_finance'
    if any(k in s for k in ['עורכי דין', 'הנדסה', 'תכנון', 'תיווך', 'ראיית חשבון', 'רואי חשבון']):
        return 'offices', 'offices_law_eng'
    if any(k in s for k in ['משרד', 'פירסום', 'פרסום', 'חברת בת']) and 'פארה רפואי' not in s:
        return 'offices', 'offices_general'
    if any(k in s for k in ['מרפאה פרטית', 'קופות חולים', 'מעבדות רפואיות', 'בית חולים']):
        return 'health', 'health_clinics'
    if any(k in s for k in ['שיניים', 'פארה רפואי', 'מרפאות לבעלי חיים', 'רפוא']):
        return 'health', 'health_dental'
    if 'מרקחת' in s:
        return 'health', 'health_pharma'
    if 'בית אבות' in s:
        return 'health', 'health_elderly'
    if any(k in s for k in ['כושר', 'ספורט', 'התעמלות', 'ריקודים', 'בריכת שחיה']):
        return 'leisure', 'leisure_sport'
    if any(k in s for k in ['אמן', 'הקלטות', 'צילום', 'גלריה', 'סטודיו']):
        return 'leisure', 'leisure_art'
    if any(k in s for k in ['בילוי ופנאי', 'ארועים', 'מופעי תרבות', 'תיאטרון', 'מוזיאון', 'קולנוע']):
        return 'leisure', 'leisure_culture'
    if 'מלון' in s:
        return 'leisure', 'leisure_hotels'
    if any(k in s for k in ['בתי ספר', 'מוסדות חינוך', 'תנועות נוער', 'מכללה', 'אוניברסיטה']):
        return 'education', 'edu_schools'
    if 'גני ילדים' in s or 'מעון' in s:
        return 'education', 'edu_kinder'
    if any(k in s for k in ['מוסך', 'תחנות דלק', 'דלק', 'תיקון צמיגים']):
        return 'industry', 'industry_garages'
    if 'מחסנ' in s:
        return 'industry', 'industry_warehouses'
    if any(k in s for k in ['נגרות', 'מרפדיות', 'בית דפוס']):
        return 'industry', 'industry_wood_print'
    if any(k in s for k in ['תעשייה', 'תעשית', 'מלאכה', 'מסגריות']):
        return 'industry', 'industry_manuf'
    if any(k in s for k in ['מספרה', 'מכוני יופי', 'בית מרחץ']):
        return 'services', 'services_beauty'
    if any(k in s for k in ['מחלקות העירייה', 'אגודים', 'אירגונים', 'בתי כנסת', 'בתי תפילה', 'שגרירויות', 'מוסדות ציבור']):
        return 'services', 'services_public'
    if any(k in s for k in ['שרותים', 'שירותים', 'מכבסה', 'תיקון', 'נסיעות']):
        return 'services', 'services_general'
    if 'מסחר' in s or 'חנות' in s:
        return 'retail', 'retail_general'
    return 'services', 'services_general'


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


def minmax_100(series):
    s = pd.to_numeric(series, errors='coerce')
    mn, mx = s.min(), s.max()
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        return pd.Series(50.0, index=series.index)
    return ((s - mn) / (mx - mn) * 100.0).round(1)


def try_load_official_gis_polygons(nbhd_names, df_biz):
    try:
        import geopandas as gpd
    except ImportError:
        return None, None, None

    gis_path = None
    if os.path.exists(LOCAL_GIS_FILE):
        gis_path = LOCAL_GIS_FILE
    else:
        try:
            import urllib.request
            urllib.request.urlretrieve(GIS_LAYER_511_URL, LOCAL_GIS_FILE)
            gis_path = LOCAL_GIS_FILE
        except Exception:
            return None, None, None

    if not os.path.exists(MAPPING_FILE):
        return None, None, None

    gdf_gis = gpd.read_file(gis_path)
    gdf_gis = gdf_gis.set_crs(epsg=4326) if gdf_gis.crs is None else gdf_gis.to_crs(epsg=4326)
    name_col = next((c for c in ['shem_shchuna', 'SHEM_SHCHUNA', 'name', 'NAME'] if c in gdf_gis.columns), None)
    if name_col is None:
        return None, None, None

    df_map = pd.read_csv(MAPPING_FILE)
    df_map.columns = df_map.columns.str.strip()
    gis_to_census = {}
    for _, row in df_map.iterrows():
        cu = str(row['Census_Unit']).strip()
        for part in str(row['GIS_Neighborhoods']).split('|'):
            gis_to_census[part.strip()] = cu

    gdf_gis['gis_clean'] = gdf_gis[name_col].astype(str).str.strip()
    gdf_gis['Census_Unit'] = gdf_gis['gis_clean'].map(gis_to_census)
    gdf_dissolved = gdf_gis.dropna(subset=['Census_Unit']).dissolve(by='Census_Unit').reset_index()

    gdf_biz = gpd.GeoDataFrame(
        df_biz[['זיהוי']].copy(),
        geometry=gpd.points_from_xy(df_biz['מרכז Lon'], df_biz['מרכז Lat']),
        crs='EPSG:4326'
    )
    joined = gpd.sjoin(gdf_biz, gdf_dissolved[['Census_Unit', 'geometry']], how='left', predicate='within')
    joined = joined[~joined.index.duplicated(keep='first')]
    biz_nbhd_series = joined['Census_Unit']

    poly_map, bounds_map = {}, {}
    for _, row in gdf_dissolved.iterrows():
        cu = row['Census_Unit']
        geom = row.geometry
        if geom.geom_type == 'MultiPolygon':
            geom = max(geom.geoms, key=lambda g: g.area)
        geom = geom.simplify(0.00018, preserve_topology=True)
        ring = [[round(y, 5), round(x, 5)] for x, y in geom.exterior.coords]
        minx, miny, maxx, maxy = geom.bounds
        poly_map[cu] = ring
        bounds_map[cu] = [round(miny, 5), round(minx, 5), round(maxy, 5), round(maxx, 5)]

    return poly_map, bounds_map, biz_nbhd_series


def build_voronoi_fallback_polygons(nbhd_names, df_biz, df_stops):
    cos_lat = np.cos(np.radians(32.08))
    all_lon = np.concatenate([
        df_biz['מרכז Lon'].dropna().values,
        df_stops['stop_lon'].dropna().values,
        [NBHD_GEO[n][1] for n in nbhd_names]
    ])
    all_lat = np.concatenate([
        df_biz['מרכז Lat'].dropna().values,
        df_stops['stop_lat'].dropna().values,
        [NBHD_GEO[n][0] for n in nbhd_names]
    ])
    mask = (all_lon >= 34.738) & (all_lon <= 34.855) & (all_lat >= 32.028) & (all_lat <= 32.148)
    pts = MultiPoint(list(zip(all_lon[mask], all_lat[mask])))
    tlv_hull = shapely.concave_hull(pts, ratio=0.14, allow_holes=False)
    tlv_outline = tlv_hull.buffer(0.0022).buffer(-0.0008).simplify(0.0006, preserve_topology=True)

    coords = np.array([[NBHD_GEO[n][1], NBHD_GEO[n][0]] for n in nbhd_names])
    coords_m = np.column_stack([coords[:, 0] * cos_lat, coords[:, 1]])
    cx, cy = coords_m.mean(axis=0)
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    dummies = np.column_stack([cx + 0.5 * np.cos(angles), cy + 0.5 * np.sin(angles)])
    vor = Voronoi(np.vstack([coords_m, dummies]))

    poly_map, bounds_map = {}, {}
    for idx, name in enumerate(nbhd_names):
        reg_idx = vor.point_region[idx]
        verts = vor.regions[reg_idx]
        poly_m = Polygon([vor.vertices[v] for v in verts if v >= 0])
        poly_ll = Polygon([(x / cos_lat, y) for x, y in poly_m.exterior.coords])
        clipped = poly_ll.intersection(tlv_outline)
        if clipped.geom_type == 'MultiPolygon':
            clipped = max(clipped.geoms, key=lambda g: g.area)
        clipped = clipped.simplify(0.00025, preserve_topology=True)
        ring = [[round(y, 5), round(x, 5)] for x, y in clipped.exterior.coords]
        minx, miny, maxx, maxy = clipped.bounds
        poly_map[name] = ring
        bounds_map[name] = [round(miny, 5), round(minx, 5), round(maxy, 5), round(maxx, 5)]
    return poly_map, bounds_map


def main():
    df_acc = extract_access_scores_from_notebook('ניתוח_מפקד_אוכלוסין_פרויקט_ויזואליזציה_כולל_מדד.ipynb')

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
    df_c['NonCar_Sustainable_pcnt'] = (df_c['PT_Public_pcnt'] + df_c['Active_Micro_pcnt']).round(1)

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

    df_stops = pd.read_csv('Bus_Stops_TLV.csv')
    df_biz = pd.read_csv('Business_TLV_csv.csv')

    LAT_M = 110889.0
    LON_M = 111320.0 * np.cos(np.radians(32.08))

    stop_xy = np.column_stack([df_stops['stop_lat'].values * LAT_M, df_stops['stop_lon'].values * LON_M])
    biz_xy = np.column_stack([df_biz['מרכז Lat'].values * LAT_M, df_biz['מרכז Lon'].values * LON_M])

    tree_stops = cKDTree(stop_xy)
    nearest_d, nearest_idx = tree_stops.query(biz_xy, k=1)
    neighbors_400 = tree_stops.query_ball_point(biz_xy, r=400.0)

    counts_400 = np.array([len(nb) for nb in neighbors_400], dtype=float)
    avg_dist_400 = np.empty(len(df_biz), dtype=float)
    for i, nbs in enumerate(neighbors_400):
        if len(nbs) == 0:
            avg_dist_400[i] = 400.0
        else:
            dx = stop_xy[nbs, 0] - biz_xy[i, 0]
            dy = stop_xy[nbs, 1] - biz_xy[i, 1]
            avg_dist_400[i] = np.mean(np.hypot(dx, dy))

    p_count = pd.Series(counts_400).rank(pct=True).values * 100.0
    p_dist_rev = (1.0 - pd.Series(avg_dist_400).rank(pct=True).values) * 100.0
    df_biz['biz_access_score'] = np.round(0.5 * p_count + 0.5 * p_dist_rev, 1)
    df_biz['biz_access_level'] = pd.qcut(
        df_biz['biz_access_score'], q=3, labels=['נמוך', 'בינוני', 'גבוה']
    ).astype(str)
    df_biz['stops_400m'] = counts_400.astype(int)
    df_biz['avg_dist_400m'] = np.round(avg_dist_400, 0).astype(int)
    df_biz['nearest_stop_m'] = np.round(nearest_d, 0).astype(int)
    df_biz['nearest_stop_name'] = df_stops['stop_name'].values[nearest_idx]

    classified = [classify_business(u) for u in df_biz['שימוש']]
    df_biz['cat_id'] = [c[0] for c in classified]
    df_biz['subcat_id'] = [c[1] for c in classified]

    nbhd_names = list(NBHD_GEO.keys())
    poly_map, bounds_map, gis_biz_nbhd = try_load_official_gis_polygons(nbhd_names, df_biz)
    vor_poly, vor_bounds = build_voronoi_fallback_polygons(nbhd_names, df_biz, df_stops)

    nbhd_xy = np.array([[NBHD_GEO[n][0] * LAT_M, NBHD_GEO[n][1] * LON_M] for n in nbhd_names])
    _, nearest_nbhd_idx = cKDTree(nbhd_xy).query(biz_xy, k=1)
    fallback_nbhd = pd.Series([nbhd_names[i] for i in nearest_nbhd_idx], index=df_biz.index)

    if gis_biz_nbhd is not None:
        df_biz['neighborhood'] = gis_biz_nbhd.fillna(fallback_nbhd)
        for n in nbhd_names:
            if n not in poly_map:
                poly_map[n] = vor_poly[n]
                bounds_map[n] = vor_bounds[n]
        poly_source = 'official_gis_511'
    else:
        df_biz['neighborhood'] = fallback_nbhd
        poly_map, bounds_map = vor_poly, vor_bounds
        poly_source = 'voronoi_fallback'

    df_act = df_biz[df_biz['cat_id'].notna()].copy()

    cat_ids = [c['id'] for c in BUSINESS_TAXONOMY]
    subcat_ids = [sc['id'] for c in BUSINESS_TAXONOMY for sc in c['subcategories']]
    cat_to_idx = {cid: i for i, cid in enumerate(cat_ids)}
    subcat_to_idx = {sid: i for i, sid in enumerate(subcat_ids)}

    for c in BUSINESS_TAXONOMY:
        sub_c = df_act[df_act['cat_id'] == c['id']]
        c['total'] = int(len(sub_c))
        c['high'] = int((sub_c['biz_access_level'] == 'גבוה').sum())
        for sc in c['subcategories']:
            sub_sc = df_act[df_act['subcat_id'] == sc['id']]
            sc['total'] = int(len(sub_sc))
            sc['high'] = int((sub_sc['biz_access_level'] == 'גבוה').sum())

    biz_nbhd = df_act.groupby('neighborhood').agg(
        total_businesses=('זיהוי', 'count'),
        biz_high_count=('biz_access_level', lambda s: int((s == 'גבוה').sum())),
        biz_access_mean=('biz_access_score', 'mean'),
        biz_median_dist_m=('nearest_stop_m', 'median'),
        biz_mean_stops_400m=('stops_400m', 'mean'),
    ).reset_index()
    biz_nbhd['biz_high_pct'] = (biz_nbhd['biz_high_count'] / biz_nbhd['total_businesses'] * 100.0).round(1)
    biz_nbhd['biz_access_mean'] = biz_nbhd['biz_access_mean'].round(1)
    biz_nbhd['biz_median_dist_m'] = biz_nbhd['biz_median_dist_m'].round(1)
    biz_nbhd['biz_mean_stops_400m'] = biz_nbhd['biz_mean_stops_400m'].round(1)

    cat_stats_by_nbhd = {n: {} for n in nbhd_names}
    for (nb, cid), grp in df_act.groupby(['neighborhood', 'cat_id']):
        if nb in cat_stats_by_nbhd:
            cat_stats_by_nbhd[nb][cid] = [int(len(grp)), int((grp['biz_access_level'] == 'גבוה').sum())]
    for (nb, sid), grp in df_act.groupby(['neighborhood', 'subcat_id']):
        if nb in cat_stats_by_nbhd:
            cat_stats_by_nbhd[nb][sid] = [int(len(grp)), int((grp['biz_access_level'] == 'גבוה').sum())]

    df_m = df_c[[
        'shchuna', 'nameSchuna', 'pop_approx', 'age_median', 'WrkY_pcnt',
        'weighted_median_wage', 'monthly_median_wage', 'high_status_occup_pcnt',
        'academic_pcnt', 'HousingDens_avg', 'socio_economic_score', 'living_standard',
        'Car_Private_pcnt', 'PT_Public_pcnt', 'Bus_pcnt', 'Train_pcnt',
        'Active_Micro_pcnt', 'Other_Transport_pcnt', 'NonCar_Sustainable_pcnt',
        'walk5_pcnt', 'see5_pcnt', 'walk_see_pcnt'
    ]].merge(
        df_acc[['nameSchuna', 'Access_Score', 'Access_Level', 'c_service', 'c_supply', 'c_cover', 'c_prox', 'c_lanes']],
        on='nameSchuna', how='left'
    ).merge(
        biz_nbhd, left_on='nameSchuna', right_on='neighborhood', how='left'
    ).drop(columns=['neighborhood'])

    df_m['lat'] = df_m['nameSchuna'].map(lambda n: NBHD_GEO[n][0])
    df_m['lon'] = df_m['nameSchuna'].map(lambda n: NBHD_GEO[n][1])
    df_m['geo_zone'] = df_m['nameSchuna'].map(lambda n: NBHD_GEO[n][2])
    df_m['Access_Level'] = df_m['Access_Level'].fillna('לא מדורגת')
    df_m['pop_approx'] = df_m['pop_approx'].round(0)
    df_m['total_businesses'] = df_m['total_businesses'].fillna(0).astype(int)
    df_m['biz_high_count'] = df_m['biz_high_count'].fillna(0).astype(int)
    df_m['biz_high_pct'] = df_m['biz_high_pct'].fillna(0.0)
    df_m['biz_access_mean'] = df_m['biz_access_mean'].fillna(0.0)

    df_m['norm_access'] = df_m['Access_Score'].round(1)
    df_m['norm_living'] = minmax_100(df_m['socio_economic_score'])
    df_m['norm_employment'] = minmax_100(df_m['WrkY_pcnt'])
    df_m['norm_noncar'] = minmax_100(df_m['NonCar_Sustainable_pcnt'])

    df_m.to_csv('neighborhoods_summary.csv', index=False, encoding='utf-8-sig')

    zone_order = ['מרכז העיר', 'דרום העיר', 'יפו', 'מזרח העיר', 'צפון עבר הירקון']
    ranked = df_m[df_m['Access_Score'].notna()].copy()
    zone_summary = []
    for z in zone_order:
        gz = ranked[ranked['geo_zone'] == z]
        liv = round(float(gz['norm_living'].mean()), 1)
        acc = round(float(gz['norm_access'].mean()), 1)
        z_nbhds = set(gz['nameSchuna'])
        z_biz = df_act[df_act['neighborhood'].isin(z_nbhds)]
        biz_acc = round(float(z_biz['biz_access_score'].mean()), 1) if len(z_biz) else 0.0
        biz_high_pct = round(float((z_biz['biz_access_level'] == 'גבוה').mean() * 100.0), 1) if len(z_biz) else 0.0
        pt = round(float(gz['PT_Public_pcnt'].mean()), 1)
        overall = round((liv + acc + biz_acc + min(pt * 2.5, 100.0)) / 4.0, 1)
        zone_summary.append({
            'zone': z,
            'n_neighborhoods': int(len(gz)),
            'total_pop': int(gz['pop_approx'].sum()),
            'living_avg': liv,
            'access_avg': acc,
            'biz_access_avg': biz_acc,
            'biz_high_pct': biz_high_pct,
            'pt_usage_avg': pt,
            'overall_avg': overall,
        })

    nbhd_to_idx = {n: i for i, n in enumerate(df_m['nameSchuna'])}
    df_high = df_act[df_act['biz_access_level'] == 'גבוה']

    name_vocab, addr_vocab, use_vocab, stop_vocab = [], [], [], []
    name_map, addr_map, use_map, stop_map = {}, {}, {}, {}
    def get_id(val, vocab, vmap):
        if val not in vmap:
            vmap[val] = len(vocab)
            vocab.append(val)
        return vmap[val]

    def clean_holder_name(raw_val):
        if pd.isna(raw_val):
            return None
        s = str(raw_val).strip()
        if not s or s.lower() == 'nan':
            return None
        if re.search(r'[\u0590-\u05FF]', s):
            m = re.search(r'\s+(["\'\(]*[A-Za-z][A-Za-z0-9&\.\-\'"\/\(\),\s]{2,})$', s)
            if m and len(re.findall(r'[A-Za-z]', m.group(1))) >= 3:
                cand = s[:m.start()].strip()
                if len(cand) >= 3 and re.search(r'[\u0590-\u05FF]', cand):
                    s = cand
        s = re.sub(r'\s+', ' ', s).strip().rstrip('/- ')
        if len(s) > 48:
            s = s[:46].rstrip() + '…'
        return s

    est_years = pd.to_datetime(df_act['תאריך הקמה'], format='%d/%m/%Y %H:%M', errors='coerce').dt.year
    areas_sqm = pd.to_numeric(df_act['שטח'], errors='coerce').fillna(0).round(0).astype(int)

    all_biz_compact = []
    for idx_row, r in df_act.iterrows():
        holder = clean_holder_name(r['שם מחזיק ראשי'])
        use_clean = str(r['שימוש']).strip().replace('"', '')
        name_ref = get_id(holder, name_vocab, name_map) if holder else -1
        street = str(r['שם רחוב']).strip() if pd.notna(r['שם רחוב']) else ''
        house = str(r['מספר בית']).strip() if pd.notna(r['מספר בית']) else ''
        if house.endswith('.0'):
            house = house[:-2]
        addr = f"{street} {house}".strip() if street else 'תל אביב-יפו'
        yr_val = int(est_years.loc[idx_row]) if pd.notna(est_years.loc[idx_row]) else 0
        area_val = int(areas_sqm.loc[idx_row])
        all_biz_compact.append([
            round(float(r['מרכז Lat']), 5),
            round(float(r['מרכז Lon']), 5),
            nbhd_to_idx[r['neighborhood']],
            cat_to_idx[r['cat_id']],
            subcat_to_idx[r['subcat_id']],
            float(r['biz_access_score']),
            int(r['stops_400m']),
            int(r['avg_dist_400m']),
            name_ref,
            get_id(addr, addr_vocab, addr_map),
            get_id(use_clean, use_vocab, use_map),
            get_id(str(r['nearest_stop_name']), stop_vocab, stop_map),
            area_val,
            yr_val
        ])

    nbhd_records = []
    for _, r in df_m.iterrows():
        rec = {}
        for k, v in r.items():
            if isinstance(v, (float, np.floating)) and np.isnan(v):
                rec[k] = None
            elif isinstance(v, (np.integer,)):
                rec[k] = int(v)
            elif isinstance(v, (np.floating,)):
                rec[k] = float(v)
            else:
                rec[k] = v
        nm = rec['nameSchuna']
        rec['polygon'] = poly_map[nm]
        rec['bounds'] = bounds_map[nm]
        rec['cat_stats'] = cat_stats_by_nbhd.get(nm, {})
        nbhd_records.append(rec)

    city_stats = {
        'n_neighborhoods': int(len(df_m)),
        'n_ranked': int(len(ranked)),
        'total_pop': int(df_m['pop_approx'].sum()),
        'min_pop': int(ranked['pop_approx'].min()),
        'max_pop': int(ranked['pop_approx'].max()),
        'min_pop_name': str(ranked.loc[ranked['pop_approx'].idxmin(), 'nameSchuna']),
        'max_pop_name': str(ranked.loc[ranked['pop_approx'].idxmax(), 'nameSchuna']),
        'total_businesses_raw': int(len(df_biz)),
        'total_businesses_active': int(len(df_act)),
        'total_businesses_high': int(len(df_high)),
        'total_bus_stops': int(len(df_stops)),
        'mean_access': round(float(ranked['norm_access'].mean()), 1),
        'mean_living': round(float(ranked['norm_living'].mean()), 1),
        'high_access_cutoff': round(float(df_high['biz_access_score'].min()), 1),
        'mid_access_cutoff': round(float(df_act[df_act['biz_access_level'] == 'בינוני']['biz_access_score'].min()), 1),
        'polygon_source': poly_source,
    }

    payload = {
        'city_stats': city_stats,
        'neighborhoods': nbhd_records,
        'zone_summary': zone_summary,
        'business_taxonomy': BUSINESS_TAXONOMY,
        'cat_ids': cat_ids,
        'subcat_ids': subcat_ids,
        'name_vocab': name_vocab,
        'addr_vocab': addr_vocab,
        'use_vocab': use_vocab,
        'stop_vocab': stop_vocab,
        'all_businesses': all_biz_compact,
    }

    with open('dashboard_data.json', 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, separators=(',', ':'))

    print(f"Saved dashboard_data.json ({os.path.getsize('dashboard_data.json')/1024:.1f} KB) | all_biz={len(all_biz_compact):,}")

if __name__ == '__main__':
    main()
