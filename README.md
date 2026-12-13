# נגישות לתחבורה ציבורית, דמוגרפיה ותעסוקה בתל אביב-יפו

פרויקט גמר בקורס **ויזואליזציה של מידע** (סמסטר א', תשפ"ז).

## קישורים חיים (GitHub Pages)
* **דאשבורד אינטראקטיבי ראשי (שלב 4):** `index.html`
* **גלריית כל 10 החלופות הוויזואליות (שלב 3):** `alternatives_gallery.html`

## מבנה הקבצים בפרויקט
* `index.html` — אפליקציית הווב הראשית (Plotly.js + Carto Positron + Linking & Brushing).
* `alternatives_gallery.html` — תצוגה משווה של כל 10 העיצובים החלופיים (חלופה א' מול ב' לכל מטלה).
* `dashboard_data.json` — קובץ נתונים מעובד ומאוחד שנטען ישירות ע"י הדאשבורד.
* `neighborhoods_summary.csv` — טבלת סיכום של 57 יחידות המפקד וכלל המדדים.
* `preprocess_data.py` — סקריפט העיבוד המוקדם (שילוב מפקד 2022, ציוני המודל, 39,401 בתי עסק ו-1,279 תחנות אוטובוס).
* `generate_all_visualizations.py` — סקריפט להפקת כל 10 התרשימים (שלב 3 + שלב 4) כקבצי PNG.
* `ניתוח_מפקד_אוכלוסין_פרויקט_ויזואליזציה_כולל_מדד.ipynb` — מחברת הניתוח ובניית מודל הנגישות (`access_scores`).

## מקורות הנתונים
* מפקד האוכלוסין 2022 (למ"ס / עיריית תל אביב-יפו) — `מפקד אוכלוסין.xlsx`
* מאגר בתי עסק ותשתיות תחבורה עירוניות (עיריית ת"א GIS) — `Business_TLV_csv.csv`, `Bus_Stops_TLV.csv`, `BusStops_Count_per_Nieghborhood_CSV.csv`, `Train Stations Count per Neighborhood csv.csv`, `Public_Transport_Lanes.xlsx`
* נתוני GTFS משרד התחבורה — קובץ `stop_times.txt` (572MB) אינו מועלה ל-GitHub בשל מגבלת גודל קובץ (100MB), וזמין להורדה חופשית מאתר משרד התחבורה (`gtfs.mot.gov.il`).
