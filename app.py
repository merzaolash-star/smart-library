import os
import re
import pickle
from urllib.parse import quote
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

LOANS = 'loans.csv'
DATA = 'books_model.pkl'
EXTRA = 'extra_books.csv'
DELETED = 'deleted_books.csv'
MEDIA = 'book_media.csv'
HINDAWI = 'books_links_updated.csv'
EXTRA_COLS = ['BookName', 'AuthorName', 'AboutBook', 'Category']
CAT_COLORS = {
    'بوليسي وألغاز': '#6D4C41', 'مسرح': '#8E6E53', 'شعر': '#A1887F',
    'تاريخ وحروب': '#5D4037', 'علوم وفلسفة': '#7B5E57', 'رواية وقصص': '#9C7A5B',
    'دين': '#795548', 'سيرة ومذكرات': '#6B5B4B', 'فن وتصميم': '#8D6E63', 'أخرى': '#A0826D',
}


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
        return pd.read_csv(path)
    return pd.DataFrame(columns=cols)


@st.cache_resource
def load_model():
    return SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')


@st.cache_data
def load_data():
    with open(DATA, 'rb') as f:
        data = pickle.load(f)
    base = data['df'].reset_index(drop=True).copy()
    base['BookName'] = base['BookName'].astype(str)
    base['Lang'] = ['ar' if i < 1000 else 'en' for i in range(len(base))]
    base['Category'] = base.apply(classify, axis=1)
    base['Cover'] = ''
    base['ReadLink'] = ''

    media = read_list(MEDIA, ['BookName', 'Cover', 'ReadLink']).dropna(subset=['BookName']).copy()
    media['BookName'] = media['BookName'].astype(str)
    media = media.drop_duplicates('BookName', keep='last').set_index('BookName')
    if 'Cover' in media:
        base['Cover'] = base['BookName'].map(media['Cover'].to_dict()).fillna('')
    if 'ReadLink' in media:
        base['ReadLink'] = base['BookName'].map(media['ReadLink'].to_dict()).fillna('')

    hl = read_list(HINDAWI, ['ID', 'BookName', 'HindawiLink']).dropna(subset=['BookName', 'HindawiLink']).copy()
    hl['BookName'] = hl['BookName'].astype(str).str.strip()
    hl['HindawiLink'] = hl['HindawiLink'].astype(str).str.strip()
    hl = hl[hl['HindawiLink'].str.startswith('http')].drop_duplicates('BookName', keep='last')
    hmap = dict(zip(hl['BookName'], hl['HindawiLink']))
    mask = base['BookName'].str.strip().isin(list(hmap.keys()))
    base.loc[mask, 'ReadLink'] = base.loc[mask, 'BookName'].str.strip().map(hmap)

    emb = np.array(data['embeddings'])
    cols = ['BookName', 'AuthorName', 'AboutBook', 'Lang', 'Category', 'Cover', 'ReadLink']
    df = base[cols]

    extra = read_list(EXTRA, EXTRA_COLS).dropna(subset=['BookName', 'AboutBook']).copy()
    if len(extra) > 0:
        extra['BookName'] = extra['BookName'].astype(str)
        extra['Lang'] = extra['BookName'].apply(lambda t: 'ar' if re.search(r'[\u0600-\u06FF]', t) else 'en')
        extra['Category'] = extra['Category'].fillna('أخرى')
        extra['Cover'] = ''
        extra['ReadLink'] = ''
        new_emb = load_model().encode(extra['AboutBook'].astype(str).tolist())
        df = pd.concat([df, extra[cols]], ignore_index=True)
        emb = np.vstack([emb, np.array(new_emb)])

    deleted = set(read_list(DELETED, ['BookName'])['BookName'].astype(str))
    keep = ~df['BookName'].astype(str).isin(deleted).values
    return df[keep].reset_index(drop=True), emb[keep]


def load_loans():
    return pd.read_csv(LOANS)


def borrow(user, book):
    loans = load_loans()
    if book in set(loans['BookName'].dropna().astype(str)):
        return 'الكتاب مستعار حالياً'
    new = pd.DataFrame([{'user': user, 'BookName': book,
                         'borrowed_at': pd.Timestamp.now().strftime('%Y-%m-%d')}])
    pd.concat([loans, new], ignore_index=True).to_csv(LOANS, index=False)
    return 'تمت الاستعارة'


def give_back(book):
    loans = load_loans()
    loans = loans[loans['BookName'].astype(str) != book]
    loans.to_csv(LOANS, index=False)
    return 'تم الإرجاع'


def add_book(name, author, about, cat):
    if cat == 'تلقائي':
        cat = classify({'BookName': name, 'AboutBook': about})
    extra = read_list(EXTRA, EXTRA_COLS)
    new = pd.DataFrame([{'BookName': name, 'AuthorName': author, 'AboutBook': about, 'Category': cat}])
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


def personal_recommend(df, embeddings, user, count=6):
    loans = load_loans()
    mine = loans[loans['user'] == user]['BookName'].astype(str).tolist()
    positions = np.where(df['BookName'].astype(str).isin(mine).values)[0]
    if len(positions) == 0:
        return None
    profile = embeddings[positions].mean(axis=0).reshape(1, -1)
    scores = cosine_similarity(profile, embeddings)[0]
    borrowed = set(loans['BookName'].dropna().astype(str))
    result, seen = [], set()
    for i in scores.argsort()[::-1]:
        name = str(df.iloc[i]['BookName'])
        author = str(df.iloc[i]['AuthorName'])
        if name in borrowed or author in seen:
            continue
        seen.add(author)
        result.append(int(i))
        if len(result) == count:
            break
    return result


def top_k(scores, langs, lang, k):
    idx = [i for i in range(len(langs)) if langs[i] == lang]
    return sorted(idx, key=lambda i: scores[i], reverse=True)[:k]


def read_info(title, lang, link):
    if isinstance(link, str) and link.startswith('http'):
        if link.lower().endswith('.pdf'):
            return link, 'قراءة PDF'
        return link, 'صفحة الكتاب'
    q = quote(title)
    if lang == 'en':
        return f'https://www.gutenberg.org/ebooks/search/?query={q}', 'ابحث عن الكتاب'
    return f'https://www.google.com/search?q={q}+هنداوي', 'ابحث عن الكتاب'


def show_cover(cover, cat, title):
    if isinstance(cover, str) and cover.startswith('http'):
        st.image(cover, use_container_width=True)
    else:
        color = CAT_COLORS.get(cat, '#A0826D')
        st.markdown(
            f"<div style='height:240px;background:{color};border-radius:10px;"
            f"display:flex;align-items:center;justify-content:center;color:white;"
            f"text-align:center;padding:12px;font-size:17px;font-weight:600'>{title}</div>",
            unsafe_allow_html=True)


def card(r, key, user, borrowed):
    name = str(r['BookName'])
    with st.container(border=True):
        show_cover(r['Cover'], r['Category'], name)
        st.markdown(f"**{name}**")
        st.caption(str(r['AuthorName']))
        if name in borrowed:
            st.markdown(":orange[مستعار]")
            if st.button("أرجع", key=f"ret_{key}"):
                st.session_state['flash'] = give_back(name)
                st.rerun()
        else:
            st.markdown(":green[متاح]")
            if st.button("استعر", key=f"bor_{key}"):
                if user.strip():
                    st.session_state['flash'] = borrow(user.strip(), name)
                    st.rerun()
                else:
                    st.toast("اكتب اسم المستخدم من القايمة الجانبية أول")
        link, label = read_info(name, r['Lang'], r['ReadLink'])
        st.link_button(label, link)


def show_cards(rows, prefix, user, borrowed):
    for start in range(0, len(rows), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            pos = start + j
            if pos >= len(rows):
                break
            with col:
                card(rows.iloc[pos], f"{prefix}_{pos}", user, borrowed)
                
df, embeddings = load_data()
model = load_model()
langs = df['Lang'].tolist()
borrowed = set(load_loans()['BookName'].dropna().astype(str))

st.markdown("""
<style>
section[data-testid="stSidebar"] label p {font-size: 22px !important; font-weight: 700;}
section[data-testid="stSidebar"] h2 {font-size: 28px;}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {margin-bottom: 14px;}
</style>
""", unsafe_allow_html=True)

st.title("المكتبة الذكية")

if 'flash' in st.session_state:
    st.toast(st.session_state.pop('flash'))

page = st.sidebar.radio("اختار الصفحة", ["البحث الذكي", "تصفح واستعارة الكتب", "اقترح لي", "كتبي المستعارة", "إدارة الكتب"])
st.sidebar.markdown("<br><br><br>", unsafe_allow_html=True)
st.sidebar.image("sidebar.png", width=260)
user = st.sidebar.text_input("اسم المستخدم (للاستعارة والاقتراح)")

if page == "البحث الذكي":
    st.subheader("كتب مختارة")
    show_cards(df.sample(12, random_state=7).reset_index(drop=True), 'home', user, borrowed)
    st.divider()
    query = st.text_input("ابحث عن كتاب أو موضوع بالعربي أو الإنكليزي")
    if st.button("ابحث") and query:
        q = model.encode([query])
        scores = cosine_similarity(q, embeddings)[0]
        st.session_state['results'] = top_k(scores, langs, 'ar', 3) + top_k(scores, langs, 'en', 3)
    if 'results' in st.session_state:
        st.subheader("نتائج البحث")
        show_cards(df.iloc[st.session_state['results']].reset_index(drop=True), 'search', user, borrowed)

elif page == "تصفح واستعارة الكتب":
    st.subheader("الكتب المتوفرة")
    c1, c2 = st.columns([1, 2])
    cat = c1.selectbox("اختار القسم", ['الكل'] + sorted(df['Category'].unique()))
    search = c2.text_input("ابحث عن اسم الكتاب")
    view = df if cat == 'الكل' else df[df['Category'] == cat]
    if search:
        view = view[view['BookName'].astype(str).str.contains(search, case=False, regex=False, na=False)]
    st.caption(f"عدد الكتب: {len(view)}")
    show_cards(view.head(30).reset_index(drop=True), 'browse', user, borrowed)

elif page == "اقترح لي":
    if not user:
        st.info("اكتب اسم المستخدم من القايمة الجانبية")
    else:
        if st.button("اقترح لي"):
            st.session_state['rec'] = personal_recommend(df, embeddings, user)
            if st.session_state['rec'] is None:
                st.warning("ما عندك استعارات بعد. استعر كتاب أول")
        if st.session_state.get('rec'):
            st.subheader("كتب تناسب ذوقك")
            show_cards(df.iloc[st.session_state['rec']].reset_index(drop=True), 'rec', user, borrowed)

elif page == "كتبي المستعارة":
    if not user:
        st.info("اكتب اسم المستخدم من القايمة الجانبية")
    else:
        mine = load_loans()
        mine = mine[mine['user'] == user]['BookName'].astype(str).tolist()
        if not mine:
            st.info("ما عندك كتب مستعارة")
        else:
            st.subheader("كتبي المستعارة")
            sub = df[df['BookName'].astype(str).isin(mine)].reset_index(drop=True)
            show_cards(sub, 'mine', user, borrowed)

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
                
