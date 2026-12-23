import os
import re
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import requests
from urllib.parse import quote
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

LOANS = 'loans.csv'
DATA = 'books_model.pkl'
EXTRA = 'extra_books.csv'
DELETED = 'deleted_books.csv'
MEDIA = 'book_media_hindawi.csv'
RAW_BASE = 'https://raw.githubusercontent.com/merzaolash-star/smart-library/main/'
GITHUB_RAW_MEDIA_URL = (
    'https://raw.githubusercontent.com/merzaolash-star/smart-library/main/book_media_hindawi.csv'
)
EXTRA_COLS = ['BookName', 'AuthorName', 'AboutBook', 'Category']
CAT_COLORS = {
    'بوليسي وألغاز': '#6D4C41', 'مسرح': '#8E6E53', 'شعر': '#A1887F',
    'تاريخ وحروب': '#5D4037', 'علوم وفلسفة': '#7B5E57', 'رواية وقصص': '#9C7A5B',
    'دين': '#795548', 'سيرة ومذكرات': '#6B5B4B', 'فن وتصميم': '#8D6E63', 'أخرى': '#A0826D',
}


def norm_title(text):
    s = str(text).strip().lower()
    s = re.sub(r'[\u064b-\u065f\u0670]', '', s)
    s = re.sub(r'[إأآا]', 'ا', s)
    s = re.sub(r'ى', 'ي', s)
    s = re.sub(r'ة', 'ه', s)
    s = re.sub(r'\s+', ' ', s)
    return s


def fix_text(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ''
    s = str(s)
    if not s:
        return s

    cur = s
    for _ in range(2):
        if not re.search(r'[ÃÂÐÑâÄÅ]', cur):
            break
        converted = None
        for enc in ('cp1252', 'latin-1'):
            try:
                candidate = cur.encode(enc).decode('utf-8')
                if candidate != cur and candidate.count('\ufffd') <= cur.count('\ufffd'):
                    converted = candidate
                    break
            except Exception:
                continue
        if converted is None:
            break
        cur = converted

    cur = cur.replace('\ufffd', '').strip()
    return cur if cur else s


def read_csv_safe(path_or_url, **kwargs):
    for enc in ('utf-8-sig', 'utf-8', None):
        try:
            if enc is None:
                return pd.read_csv(path_or_url, **kwargs)
            return pd.read_csv(path_or_url, encoding=enc, **kwargs)
        except Exception:
            continue
    return pd.read_csv(path_or_url, **kwargs)


def classify(row):
    text = (str(row['BookName']) + ' ' + str(row['AboutBook'])).lower()
    words = set(re.findall(r'\w+', text))
    rules = [
        ('دين', ['دين', 'قرآن', 'الإسلام', 'religion', 'islam']),
        ('سيرة ومذكرات', ['سيرة', 'مذكرات', 'biography', 'memoir']),
        ('فن وتصميم', ['تصميم', 'فن', 'رسم', 'design', 'art']),
        ('علوم وفلسفة', ['علم', 'علوم', 'فلسفة', 'فضاء', 'science', 'physics', 'universe', 'philosophy']),
        ('مسرح', ['مسرح', 'مسرحية', 'مسرحيات', 'play', 'drama', 'theatre']),
        ('شعر', ['شعر', 'ديوان', 'قصيدة', 'poetry', 'poem']),
        ('بوليسي وألغاز', ['لغز', 'ألغاز', 'بوليسي', 'mystery', 'detective', 'thriller']),
        ('رواية وقصص', ['قصة', 'قصص', 'رواية', 'روائي', 'novel', 'story', 'stories', 'fiction']),
        ('تاريخ وحروب', ['تاريخ', 'تاريخي', 'حرب', 'war', 'history', 'historical', 'revolution']),
    ]
    for name, keys in rules:
        if any(k in words for k in keys):
            return name
    return 'أخرى'


def read_list(path, cols):
    if os.path.exists(path):
        return read_csv_safe(path)
    return pd.DataFrame(columns=cols)


def read_media(path, raw_url):
    cols = ['BookName', 'Cover', 'ReadLink']
    for src in (raw_url, path):
        try:
            m = read_csv_safe(src)
            for c in cols:
                if c not in m.columns:
                    m[c] = ''
            return m
        except Exception:
            continue
    return pd.DataFrame(columns=cols)


@st.cache_resource
def load_model():
    return SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')


@st.cache_data
def load_data():
    with open(DATA, 'rb') as f:
        data = pickle.load(f)
    base = data['df'].reset_index(drop=True).copy()
    base['BookName'] = base['BookName'].astype(str).apply(fix_text)
    base['AuthorName'] = base['AuthorName'].astype(str).apply(fix_text)
    base['AboutBook'] = base['AboutBook'].astype(str).apply(fix_text)
    base['Lang'] = ['ar' if i < 1000 else 'en' for i in range(len(base))]
    base['Category'] = base.apply(classify, axis=1)

    media = pd.concat([
        read_media('book_media.csv', RAW_BASE + 'book_media.csv'),
        read_media(MEDIA, GITHUB_RAW_MEDIA_URL),
    ], ignore_index=True).dropna(subset=['BookName']).copy()
    media['BookName'] = media['BookName'].astype(str).apply(fix_text)
    media_exact = media.drop_duplicates('BookName', keep='last').set_index('BookName')

    media_norm = media.copy()
    media_norm['norm_key'] = media_norm['BookName'].apply(norm_title)
    media_norm = media_norm.drop_duplicates('norm_key', keep='last').set_index('norm_key')

    exact_cover = media_exact['Cover'].to_dict()
    exact_link = media_exact['ReadLink'].to_dict()
    norm_cover = media_norm['Cover'].to_dict()
    norm_link = media_norm['ReadLink'].to_dict()

    def pick(t, ex, nm, nk):
        v = ex.get(t)
        if pd.notna(v) and str(v).strip():
            return str(v).strip()
        v2 = nm.get(norm_title(t))
        if pd.notna(v2) and str(v2).strip():
            return str(v2).strip()
        return ''

    base['Cover'] = base['BookName'].apply(lambda t: pick(t, exact_cover, norm_cover, None))
    base['ReadLink'] = base['BookName'].apply(lambda t: pick(t, exact_link, norm_link, None))

    emb = np.array(data['embeddings'])
    cols = ['BookName', 'AuthorName', 'AboutBook', 'Lang', 'Category', 'Cover', 'ReadLink']
    df = base[cols].copy()

    extra = read_list(EXTRA, EXTRA_COLS).dropna(subset=['BookName', 'AboutBook']).copy()
    if len(extra) > 0:
        extra['BookName'] = extra['BookName'].astype(str).apply(fix_text)
        extra['AuthorName'] = extra['AuthorName'].astype(str).apply(fix_text)
        extra['AboutBook'] = extra['AboutBook'].astype(str).apply(fix_text)
        extra['Lang'] = extra['BookName'].apply(
            lambda t: 'ar' if re.search(r'[\u0600-\u06FF]', t) else 'en')
        extra['Category'] = extra['Category'].fillna('أخرى')
        extra['Cover'] = ''
        extra['ReadLink'] = ''
        new_emb = load_model().encode(extra['AboutBook'].astype(str).tolist())
        df = pd.concat([df, extra[cols]], ignore_index=True)
        emb = np.vstack([emb, np.array(new_emb)])

    deleted = set(read_list(DELETED, ['BookName'])['BookName'].astype(str).apply(fix_text))
    keep = ~df['BookName'].astype(str).isin(deleted).values
    return df[keep].reset_index(drop=True), emb[keep]


def load_loans():
    loans = read_csv_safe(LOANS)
    if 'BookName' in loans.columns:
        loans['BookName'] = loans['BookName'].astype(str).apply(fix_text)
    return loans


def borrow(user, book):
    loans = load_loans()
    if book in set(loans['BookName'].dropna().astype(str)):
        return 'الكتاب مستعار حالياً'
    new = pd.DataFrame([{'user': user, 'BookName': book,
                         'borrowed_at': pd.Timestamp.now().strftime('%Y-%m-%d')}])
    pd.concat([loans, new], ignore_index=True).to_csv(LOANS, index=False, encoding='utf-8-sig')
    return 'تمت الاستعارة'


def give_back_user(user, book):
    loans = load_loans()
    mask = (loans['user'] == user) & (loans['BookName'].astype(str) == book)
    loans = loans[~mask]
    loans.to_csv(LOANS, index=False, encoding='utf-8-sig')
    return 'تم الإرجاع'


def add_book(name, author, about, cat):
    if cat == 'تلقائي':
        cat = classify({'BookName': name, 'AboutBook': about})
    extra = read_list(EXTRA, EXTRA_COLS)
    new = pd.DataFrame([{'BookName': name, 'AuthorName': author,
                         'AboutBook': about, 'Category': cat}])
    pd.concat([extra, new], ignore_index=True).to_csv(EXTRA, index=False, encoding='utf-8-sig')
    st.cache_data.clear()
    return 'انضاف الكتاب'


def delete_book(name):
    if name in set(load_loans()['BookName'].dropna().astype(str)):
        return 'الكتاب مستعار حالياً، ما ينحذف'
    extra = read_list(EXTRA, EXTRA_COLS)
    if name in set(extra['BookName'].astype(str)):
        extra = extra[extra['BookName'].astype(str) != name]
        extra.to_csv(EXTRA, index=False, encoding='utf-8-sig')
    else:
        deleted = read_list(DELETED, ['BookName'])
        new = pd.DataFrame([{'BookName': name}])
        pd.concat([deleted, new], ignore_index=True).to_csv(DELETED, index=False, encoding='utf-8-sig')
    st.cache_data.clear()
    return 'تم الحذف'


def personal_recommend(df, embeddings, user, count=5):
    loans = load_loans()
    mine = loans[loans['user'] == user]['BookName'].astype(str).tolist()
    positions = np.where(df['BookName'].astype(str).isin(mine).values)[0]
    if len(positions) == 0:
        return None
    profile = embeddings[positions].mean(axis=0).reshape(1, -1)
    scores = cosine_similarity(profile, embeddings)[0]
    borrowed = set(loans['BookName'].dropna().astype(str))
    result = []
    seen_authors = set()
    for i in scores.argsort()[::-1]:
        name = str(df.iloc[i]['BookName'])
        author = str(df.iloc[i]['AuthorName'])
        if name in borrowed or author in seen_authors:
            continue
        seen_authors.add(author)
        result.append((name, author))
        if len(result) == count:
            break
    return result


def top_k(scores, langs, lang, k):
    idx = [i for i in range(len(langs)) if langs[i] == lang]
    return sorted(idx, key=lambda i: scores[i], reverse=True)[:k]


def search_openlibrary(query):
    try:
        res = requests.get('https://openlibrary.org/search.json',
                           params={'q': query, 'limit': 6}, timeout=8)
        return res.json().get('docs', [])
    except Exception:
        return []


def rank_docs(docs, qvec):
    if not docs:
        return []
    texts = []
    for d in docs:
        subj = ' '.join((d.get('subject') or [])[:5])
        authors = ' '.join((d.get('author_name') or [])[:2])
        texts.append(f"{d.get('title', '')} {authors} {subj}")
    dv = model.encode(texts)
    sims = cosine_similarity(qvec, dv)[0]
    out = []
    for i in sims.argsort()[::-1][:6]:
        item = dict(docs[i])
        item['_score'] = float(sims[i])
        out.append(item)
    return out


def show_ol_cards(docs):
    for start in range(0, len(docs), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            idx = start + j
            if idx >= len(docs):
                break
            d = docs[idx]
            title = fix_text(str(d.get('title', '')))
            cover_id = d.get('cover_i')
            cover = f"https://covers.openlibrary.org/b/id/{cover_id}-M.jpg" if cover_id else ''
            authors = d.get('author_name') or []
            with col, st.container(border=True):
                show_cover(cover, 'أخرى', title)
                st.markdown(f"**{title}**")
                st.caption(fix_text(str(authors[0])) if authors else '')
                if '_score' in d:
                    sc = min(max(float(d['_score']), 0.0), 1.0)
                    st.progress(sc, text=f"التشابه بالمعنى: {round(sc * 100)}%")
                key = d.get('key', '')
                if key:
                    st.link_button("صفحة الكتاب في Open Library",
                                   f"https://openlibrary.org{key}", key=f"ol_{idx}_{key[-8:]}")


def read_info(link):
    if isinstance(link, str) and link.startswith('http'):
        if link.lower().endswith('.pdf'):
            return link, 'قراءة PDF'
        return link, 'صفحة الكتاب'
    return None, None


def book_tile(r, key, user=None, borrowed=frozenset(), ret_user=None):
    name = fix_text(str(r['BookName']))
    author = fix_text(str(r['AuthorName']))
    show_cover(r['Cover'], r['Category'], name)
    st.markdown(f"**{name}**")
    st.caption(author)
    if name in borrowed:
        st.markdown(":orange[مستعار]")
    else:
        st.markdown(":green[متاح]")
    b1, b2 = st.columns(2)
    if name in borrowed:
        if ret_user and b1.button("إرجاع", key=f"ret_{key}"):
            st.toast(give_back_user(ret_user, name))
    else:
        if user is not None and b1.button("استعر", key=f"bor_{key}"):
            if user and user.strip():
                st.toast(borrow(user.strip(), name))
            else:
                st.toast("اكتب اسم المستخدم أول")
    link_url, label = read_info(r['ReadLink'])
    if link_url:
        b2.link_button(label, link_url, key=f"lnk_{key}")


def show_grid(rows, prefix, user=None, ret_user=None):
    borrowed = set(load_loans()['BookName'].dropna().astype(str))
    for start in range(0, len(rows), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            idx = start + j
            if idx >= len(rows):
                break
            with col, st.container(border=True):
                book_tile(rows.iloc[idx], f"{prefix}_{idx}", user, borrowed, ret_user)


def show_cover(cover, cat, title):
    title = fix_text(str(title))
    cover_str = cover.strip() if isinstance(cover, str) else ''
    if cover_str.startswith('http'):
        try:
            st.image(cover_str, use_container_width=True)
            return
        except Exception:
            pass
    color = CAT_COLORS.get(cat, '#A0826D')
    st.markdown(
        f"<div style='height:240px;background:{color};border-radius:10px;"
        f"display:flex;align-items:center;justify-content:center;color:white;"
        f"text-align:center;padding:12px;font-size:17px;font-weight:600'>{title}</div>",
        unsafe_allow_html=True)


def render_search_cards(indices, scores, df, prefix):
    cols = st.columns(3)
    for j, i in enumerate(indices):
        r = df.iloc[i]
        name = fix_text(str(r['BookName']))
        author = fix_text(str(r['AuthorName']))
        with cols[j], st.container(border=True):
            show_cover(r['Cover'], r['Category'], name)
            st.markdown(f"**{name}**")
            st.caption(author)
            sc = min(max(float(scores[i]), 0.0), 1.0)
            st.progress(sc, text=f"درجة التشابه بالمعنى: {round(sc * 100)}%")
            link_url, label = read_info(r['ReadLink'])
            if link_url:
                st.link_button(label, link_url, key=f"{prefix}_{i}_{name[:12]}")


df, embeddings = load_data()
model = load_model()
langs = df['Lang'].tolist()

st.markdown("""
<style>
.stApp, [data-testid="stAppViewContainer"] {
    background-color: #F2ECE1 !important;
    color: #1F2421 !important;
}
[data-testid="stHeader"] {
    background-color: rgba(242, 236, 225, 0.85) !important;
}
section[data-testid="stSidebar"] {
    background-color: #1D4D34 !important;
    border-left: 1px solid #153A27 !important;
}
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #F4F7F5 !important;
}
section[data-testid="stSidebar"] [data-testid="stImage"] img {
    filter: brightness(0) invert(1) opacity(0.92) !important;
    border-radius: 10px;
}
section[data-testid="stSidebar"] .stRadio label > div:first-child {
    border-color: #CFE0D6 !important;
}
section[data-testid="stSidebar"] label p {font-size: 22px !important; font-weight: 700;}
section[data-testid="stSidebar"] h2 {font-size: 28px;}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {margin-bottom: 14px;}
.stTextInput input,
.stSelectbox div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #1F2421 !important;
    border: 1px solid #D5CEC0 !important;
    border-radius: 8px !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DFD7C8 !important;
    border-radius: 12px !important;
    padding: 10px !important;
}
.stButton > button,
.stLinkButton > a {
    background-color: #1D4D34 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
}
.stButton > button:hover,
.stLinkButton > a:hover {
    background-color: #153A27 !important;
}
</style>
""", unsafe_allow_html=True)

st.title("المكتبة الذكية")

page = st.sidebar.radio("اختار الصفحة", ["البحث الذكي", "تصفح واستعارة الكتب", "اقترح لي", "كتبي المستعارة", "إدارة الكتب"])
st.sidebar.markdown("<br><br><br>", unsafe_allow_html=True)
if os.path.exists("sidebar.png"):
    try:
        st.sidebar.image("sidebar.png", width=260)
    except Exception:
        pass

if page == "البحث الذكي":
    st.write("اكتب اسم الكتاب أو موضوعه بالعربي أو الإنكليزي")
    query = st.text_input("موضوع البحث")
    if st.button("ابحث") and query:
        q = model.encode([query])
        scores = cosine_similarity(q, embeddings)[0]
        ar = top_k(scores, langs, 'ar', 3)
        en = top_k(scores, langs, 'en', 3)
        st.subheader("كتب عربية")
        render_search_cards(ar, scores, df, "ar")
        st.subheader("كتب إنكليزية")
        render_search_cards(en, scores, df, "en")
        best = max(float(scores[i]) for i in (ar + en))
        if best < 0.5:
            st.info("نتايج المكتبة الداخلية ضعيفة لهذا البحث، وهذي نتايج من Open Library:")
            docs = search_openlibrary(query)
            ranked = rank_docs(docs, q)
            if ranked:
                show_ol_cards(ranked)
            else:
                st.caption("ما لقينا نتايج في Open Library.")
    else:
        st.subheader("من المكتبة")
        show_grid(df.sample(6, random_state=7).reset_index(drop=True), 'start')

elif page == "تصفح واستعارة الكتب":
    st.subheader("الكتب المتوفرة")
    c1, c2 = st.columns([1, 2])
    cat = c1.selectbox("اختار القسم", ['الكل'] + sorted(df['Category'].unique()))
    search = c2.text_input("ابحث عن اسم الكتاب")
    user = st.text_input("اسم المستخدم (لازم للاستعارة)")

    view = df if cat == 'الكل' else df[df['Category'] == cat]
    if search:
        view = view[view['BookName'].astype(str).str.contains(search, case=False, regex=False, na=False)]
    borrowed = set(load_loans()['BookName'].dropna().astype(str))
    st.caption(f"عدد الكتب: {len(view)}")

    if cat == 'الكل' and not search:
        for c in sorted(df['Category'].unique()):
            st.markdown(f"#### {c}")
            show_grid(view[view['Category'] == c].head(6).reset_index(drop=True),
                      f"cat_{abs(hash(c)) % 100000}", user)
        rows = view.iloc[0:0]
    else:
        rows = view.head(30).reset_index(drop=True)
    for start in range(0, len(rows), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            idx = start + j
            if idx >= len(rows):
                break
            r = rows.iloc[idx]
            name = str(r['BookName'])
            with col, st.container(border=True):
                book_tile(r, f"br_{idx}", user, borrowed)

elif page == "اقترح لي":
    user = st.text_input("اكتب اسم المستخدم")
    if st.button("اقترح لي") and user:
        st.session_state['rec'] = personal_recommend(df, embeddings, user)
        st.session_state['rec_user'] = user
    if 'rec' in st.session_state:
        if st.session_state['rec'] is None:
            st.warning("لايوجد لديك استعارات بعد. استعر كتاب أول")
        else:
            st.subheader("كتب مقترحة")
            recs = []
            for name, author in st.session_state['rec']:
                match = df[df['BookName'].astype(str) == name]
                if len(match) > 0:
                    recs.append(match.iloc[0])
            if recs:
                show_grid(pd.DataFrame(recs).reset_index(drop=True), 'rec', st.session_state.get('rec_user', ''))

elif page == "كتبي المستعارة":
    me = st.text_input("اكتب اسم المستخدم")
    if me:
        loans = load_loans()
        mine = loans[loans['user'] == me]['BookName'].astype(str).tolist()
        if not mine:
            st.info("ما عندك كتب مستعارة")
        else:
            st.subheader("كتبي المستعارة")
            recs = []
            for name in mine:
                match = df[df['BookName'].astype(str) == name]
                if len(match) > 0:
                    recs.append(match.iloc[0])
            if recs:
                show_grid(pd.DataFrame(recs).reset_index(drop=True), 'mine', None, me)

else:
    st.subheader("إضافة كتاب")
    new_name = st.text_input("اسم الكتاب")
    new_author = st.text_input("المؤلف")
    new_about = st.text_area("الوصف ")
    new_cat = st.selectbox("القسم", ['تلقائي'] + sorted(df['Category'].unique()))
    if st.button("أضف الكتاب"):
        if not (new_name.strip() and new_author.strip() and new_about.strip()):
            st.warning("املأ كل الخانات")
        elif new_name.strip() in set(df['BookName'].astype(str)):
            st.warning("هذا الكتاب موجود بالمكتبة")
        else:
            st.success(add_book(new_name.strip(), new_author.strip(), new_about.strip(), new_cat))

    st.divider()
    st.subheader("حذف كتاب")
    find = st.text_input("اكتب جزء من اسم الكتاب للبحث عنه")
    if find:
        found = df[df['BookName'].astype(str).str.contains(find, case=False, regex=False, na=False)]
        if len(found) == 0:
            st.info("لايوجد كتاب بهذا الاسم")
        else:
            to_delete = st.selectbox("اختار الكتاب الذي تريد حذفه", found['BookName'].astype(str).tolist()[:50])
            if st.button("احذف الكتاب"):
                result = delete_book(to_delete)
                if result.startswith('تم الحذف'):
                    st.success(result)
                else:
                    st.error(result)

    for path in [EXTRA, DELETED]:
        if os.path.exists(path):
            with open(path, 'rb') as f:
                st.download_button(f"تنزيل {path}", f.read(), file_name=path)
