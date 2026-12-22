import os
import time
import urllib.parse
import pandas as pd
import requests

INPUT_CSV = os.getenv("INPUT_CSV", "books_unified.csv")
OUTPUT_CSV = os.getenv("OUTPUT_CSV", "books_links_progress.csv")
LINK_COL = os.getenv("LINK_COL", "url")
MAX_NEW = int(os.getenv("MAX_NEW", "200"))
SAVE_EVERY = 25

HEADERS = {"User-Agent": "SmartLibraryBot/1.0 (academic project)"}

def is_missing(val) -> bool:
    if pd.isna(val):
        return True
    s = str(val).strip().lower()
    return s in ("", "nan", "none", "null", "not found")

def is_arabic(text: str) -> bool:
    return any("\u0600" <= c <= "\u06FF" for c in text)

def try_internet_archive(title: str, author: str = "") -> str:
    q = f'title:("{title}")' + (f' AND creator:("{author}")' if author else "")
    url = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode({
        "q": q, "fl[]": "identifier", "rows": 1, "output": "json",
    })
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    docs = r.json().get("response", {}).get("docs", [])
    ident = docs[0].get("identifier", "") if docs else ""
    return f"https://archive.org/details/{ident}" if ident else ""

def try_open_library(title: str, author: str = "") -> str:
    q = {"title": title}
    if author:
        q["author"] = author
    url = "https://openlibrary.org/search.json?" + urllib.parse.urlencode(q)
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    docs = r.json().get("docs", [])
    key = docs[0].get("key", "") if docs else ""
    return f"https://openlibrary.org{key}" if key else ""

def try_hindawi_search(title: str) -> str:
    try:
        r = requests.get("https://www.hindawi.org/books/", params={"q": title}, headers=HEADERS, timeout=15)
        if r.status_code == 200 and "/books/" in r.text:
            return r.url
    except Exception:
        pass
    return ""

source_path = OUTPUT_CSV if os.path.exists(OUTPUT_CSV) else INPUT_CSV
df = pd.read_csv(source_path)

if LINK_COL not in df.columns:
    df[LINK_COL] = ""
if "link_source" not in df.columns:
    df["link_source"] = ""

searched_count = 0

for idx, row in df.iterrows():
    if not is_missing(row.get(LINK_COL, "")):
        if is_missing(row.get("link_source", "")):
            df.at[idx, "link_source"] = "existing"
        continue

    if row.get("link_source") == "checked_not_found":
        continue

    if searched_count >= MAX_NEW:
        break

    title = str(row.get("title", "")).strip()
    author = str(row.get("author", "")).strip()
    if not title:
        df.at[idx, "link_source"] = "missing_title"
        continue

    providers = (
        [("hindawi_search", lambda: try_hindawi_search(title)),
         ("internet_archive", lambda: try_internet_archive(title, author))]
        if is_arabic(title)
        else
        [("internet_archive", lambda: try_internet_archive(title, author)),
         ("open_library", lambda: try_open_library(title, author))]
    )

    found_url, found_src = "", "checked_not_found"
    for src_name, fn in providers:
        try:
            candidate = fn()
        except Exception:
            candidate = ""
        if candidate:
            found_url, found_src = candidate, src_name
            break
        time.sleep(0.3)

    if found_url:
        df.at[idx, LINK_COL] = found_url
    df.at[idx, "link_source"] = found_src
    searched_count += 1

    if searched_count % SAVE_EVERY == 0:
        df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
        print(f"Saved checkpoint: {searched_count} processed")

    time.sleep(0.4)

df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
print("Final save:", OUTPUT_CSV)
print(df["link_source"].value_counts(dropna=False))
