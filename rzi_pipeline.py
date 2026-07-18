"""
Мога ли да се къпя днес? — тръба за данните (v2)
================================================================================
Промени спрямо v1:
  * разчита и стария формат на датите (22.05.2018 г.), не само 2018-05-22
  * слива повторните проби от едно и също замърсяване в ЕДИН епизод
  * смята Fisher exact + доверителен интервал вместо голи проценти
  * сравнява Офицерския с всички останали зони в СУХИ дни (главното число)
  * решетката за дъжд слиза до 0.5 мм

ПУСКАНЕ:  python rzi_pipeline2.py
(PDF-ите вече са в pdf_cache/ — няма да ги тегли пак)
"""

import re, os, sys, time
import requests
import numpy as np
import pandas as pd

# ------------------------------ НАСТРОЙКИ ------------------------------
YEARS        = range(2012, 2027)
CACHE_DIR    = "pdf_cache"
OUT_CSV      = "rzi_samples.csv"
TARGET_ZONE  = "Офицерски"
LAT, LON     = 43.2086, 27.9389

LOD_VALUE    = 7.5
E_COLI_LIMIT = 500
ENTERO_LIMIT = 200
EPISODE_GAP  = 7        # проби на по-малко от N дни = един и същ епизод
RAIN_WINDOWS = [24, 48, 72]
WET_GRID     = [0.5, 1, 2, 3, 5, 8, 10, 15, 20]
# ----------------------------------------------------------------------

BASE = "https://www.rzi-varna.com/health/mvodi-{year}.pdf"

# --- дата: и новият, и старият формат ---
D_NEW = r"\d{4}-\d{2}-\d{2}"
D_OLD = r"\d{1,2}\.\d{1,2}\.\d{4}\s*г?\.?"
DATE  = rf"(?:{D_NEW}|{D_OLD})"
VAL   = r"(?:под\s*15|<\s*15|\d+)"
ROW_RE = re.compile(rf"({DATE})\s+({DATE})?\s*({VAL})\s+({VAL})")

ZONE_STRICT = re.compile(r"Пункт за вземане на проби\s*№?\s*\.?\s*(\d+)\s*"
                         r"Наименование:?\s*(.+?)\s*$", re.MULTILINE)
ZONE_LOOSE  = re.compile(r"Наименование\s*:?\s*(.+?)\s*$", re.MULTILINE)
ZONE_NUM    = re.compile(r"Пункт[^\n]*?№?\s*\.?\s*(\d{4,5})")


def norm_date(s):
    s = s.strip()
    if re.match(r"^\d{4}-", s):
        return s
    m = re.match(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", s)
    if not m:
        return None
    return f"{m.group(3)}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"


def to_num(tok):
    tok = tok.strip()
    return LOD_VALUE if tok.startswith("под") or tok.startswith("<") else float(tok)


def download(year):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"mvodi-{year}.pdf")
    if os.path.exists(path):
        return path
    try:
        r = requests.get(BASE.format(year=year), timeout=60)
        if r.status_code != 200 or not r.content.startswith(b"%PDF"):
            return None
        open(path, "wb").write(r.content)
        time.sleep(0.5)
        return path
    except Exception:
        return None


def parse_pdf(path, year):
    import pdfplumber
    rows, zones_seen = [], set()
    with pdfplumber.open(path) as pdf:
        for pi, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            m = ZONE_STRICT.search(text)
            if m:
                code, name = m.group(1), m.group(2).strip()
            else:
                lm = ZONE_LOOSE.search(text)
                nm = ZONE_NUM.search(text)
                if not lm and not nm:
                    continue
                name = lm.group(1).strip() if lm else f"стр.{pi+1}"
                code = nm.group(1) if nm else f"p{pi+1}"
            zones_seen.add(name)
            for r in ROW_RE.finditer(text):
                date = norm_date(r.group(2) or r.group(1))
                if not date:
                    continue
                rows.append({"date": date, "year": year, "zone_code": code,
                             "zone": name,
                             "enterococci": to_num(r.group(3)),
                             "e_coli":      to_num(r.group(4))})
    return rows, zones_seen


def build():
    all_rows = []
    print("Разчитане:")
    for y in YEARS:
        p = download(y)
        if not p:
            continue
        try:
            rows, zones = parse_pdf(p, y)
            print(f"  [{y}] {len(rows):>4} проби / {len(zones):>2} зони")
            all_rows += rows
        except Exception as e:
            print(f"  [{y}] грешка: {e}")
    if not all_rows:
        sys.exit("Нищо не се разчете.")
    df = pd.DataFrame(all_rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).drop_duplicates(subset=["date", "zone"])
    df = df.sort_values("date")
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n{len(df)} проби | {df.year.nunique()} сезона | "
          f"{df.date.dt.year.min()}–{df.date.dt.year.max()}")
    return df


def get_rain(start, end):
    r = requests.get("https://archive-api.open-meteo.com/v1/archive",
                     params={"latitude": LAT, "longitude": LON,
                             "start_date": start.strftime("%Y-%m-%d"),
                             "end_date": end.strftime("%Y-%m-%d"),
                             "daily": "precipitation_sum",
                             "timezone": "Europe/Sofia"}, timeout=60)
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.DataFrame({"date": pd.to_datetime(d["time"]),
                         "precip_mm": d["precipitation_sum"]}).set_index("date").sort_index()


# ===================== ГЛАВНОТО ЧИСЛО: хроничен фон ====================
def chronic(df, rain):
    df = df.copy()
    df["r48"] = df["date"].map(rain["precip_mm"].rolling("48h").sum())
    dry = df[df["r48"].fillna(0) < 3]

    g = (dry.groupby("zone")["e_coli"]
            .agg(проби="count", медиана="median", средно="mean")
            .query("проби >= 20")
            .sort_values("медиана", ascending=False))
    print("\n" + "=" * 70)
    print("  ХРОНИЧЕН ФОН — само сухи дни (<3 мм за 48ч), всички сезони")
    print("=" * 70)
    print(g.head(8).round(1).to_string())

    off = dry[dry.zone.str.contains(TARGET_ZONE, na=False)]["e_coli"]
    rest = dry[~dry.zone.str.contains(TARGET_ZONE, na=False)]["e_coli"]
    if len(off) and len(rest):
        try:
            from scipy.stats import mannwhitneyu
            u, p = mannwhitneyu(off, rest, alternative="greater")
            ptxt = f"p = {p:.2e}"
        except ImportError:
            ptxt = "(инсталирай scipy за p-стойност)"
        print(f"\n  Офицерски (сухи дни): n={len(off)}, медиана {off.median():.0f}")
        print(f"  Всички останали:      n={len(rest)}, медиана {rest.median():.0f}")
        print(f"  Съотношение: {off.median()/max(rest.median(),1):.1f}x   {ptxt}")
    return dry


# ===================== ЕПИЗОДИ + ДЪЖД =================================
def episodes(zone):
    """Слива превишения на по-малко от EPISODE_GAP дни в един епизод."""
    exc = zone[zone.exceed].sort_values("date")
    eps, cur = [], []
    for _, row in exc.iterrows():
        if cur and (row["date"] - cur[-1]["date"]).days <= EPISODE_GAP:
            cur.append(row)
        else:
            if cur: eps.append(cur)
            cur = [row]
    if cur: eps.append(cur)
    return eps


def rain_analysis(df, rain):
    zone = df[df.zone.str.contains(TARGET_ZONE, na=False)].copy()
    for w in RAIN_WINDOWS:
        zone[f"r{w}"] = zone["date"].map(rain["precip_mm"].rolling(f"{w}h").sum())
    zone["exceed"] = ((zone.e_coli > E_COLI_LIMIT) |
                      (zone.enterococci > ENTERO_LIMIT))

    eps = episodes(zone)
    print("\n" + "=" * 70)
    print(f"  ДЪЖД → ЕПИЗОДИ  ({TARGET_ZONE}, {len(zone)} проби)")
    print("=" * 70)
    print(f"  Превишения: {int(zone.exceed.sum())} проби, "
          f"но само {len(eps)} НЕЗАВИСИМИ епизода")
    for e in eps:
        d0 = e[0]["date"].date()
        r = e[0].get("r48", float("nan"))
        print(f"    · {d0}  ({len(e)} проби)  валеж 48ч: {r:.1f} мм")

    if len(eps) < 5:
        print(f"\n  ВНИМАНИЕ: {len(eps)} епизода са твърде малко за модел.")
        print("  Не пиши 'улавя X%' — броят на случаите ще те издаде.")

    print(f"\n{'прозорец':>9}{'праг':>7}{'улавя':>8}{'фалшиви':>9}{'p (Fisher)':>12}")
    for w in RAIN_WINDOWS:
        for t in WET_GRID:
            wet = zone[f"r{w}"].fillna(0) >= t
            a = int((wet & zone.exceed).sum()); b = int((wet & ~zone.exceed).sum())
            c = int((~wet & zone.exceed).sum()); d = int((~wet & ~zone.exceed).sum())
            if a + c == 0:
                continue
            sens = a / (a + c); fpr = b / (b + d) if b + d else 0
            try:
                from scipy.stats import fisher_exact
                _, p = fisher_exact([[a, b], [c, d]], alternative="greater")
                ptxt = f"{p:.4f}"
            except ImportError:
                ptxt = "-"
            print(f"{w:>7}ч{t:>7}{sens:>7.0%}{fpr:>9.0%}{ptxt:>12}")

    zone.to_csv("oficerski_with_rain.csv", index=False, encoding="utf-8-sig")
    print("\nЗаписано: oficerski_with_rain.csv")


if __name__ == "__main__":
    df = build()
    rain = get_rain(df.date.min() - pd.Timedelta(days=5),
                    df.date.max() + pd.Timedelta(days=1))
    chronic(df, rain)
    rain_analysis(df, rain)
