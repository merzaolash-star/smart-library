import os
import re
import pickle
from html import escape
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
LINKS = 'hindawi_links.csv'
EXTRA_COLS = ['BookName', 'AuthorName', 'AboutBook', 'Category']
COVER_URL = 'https://downloads.hindawi.org/covers/304x406/{}.jpg'
PDF_URL = 'https://downloads.hindawi.org/books/{}.pdf'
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


def hindawi_id(link):
    # يطلع رقم الكتاب من رابط هنداوي، وإذا الرابط من موقع ثاني أو مو رابط يرجع None
    if not isinstance(link, str):
        return None
    if 'hindawi.org' not in link and 'safahat.org' not in link:
        return None
    m = re.search(r'/books/(\d+)', link)
    return m.group(1) if m else None


@st.cache_resource
def load_model():
    return SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')


@st.cache_data
def load_data():
    with open(DATA, 'rb') as f:
        data = pickle.load(f)
    base = data['df'].reset_index(drop=True).copy()
    base['Lang'] = ['ar' if i < 1000 else 'en' for i in range(len(base))]
    base['Category'] = base.apply(classify, axis=1)

    media = read_list(MEDIA, ['BookName', 'Cover', 'ReadLink']).dropna(subset=['BookName']).copy()
    media['BookName'] = media['BookName'].astype(str)
    media = media.drop_duplicates('BookName', keep='last').set_index('BookName')
    base['Cover'] = base['BookName'].astype(str).map(media['Cover'].to_dict()) if 'Cover' in media else ''
    base['ReadLink'] = base['BookName'].astype(str).map(media['ReadLink'].to_dict()) if 'ReadLink' in media else ''

    # الكتب العربية: نجيب الغلاف والـ PDF من رقم الكتاب عند هنداوي
    links = read_list(LINKS, ['BookName', 'HindawiLink']).dropna(subset=['BookName']).copy()
    links['BookName'] = links['BookName'].astype(str)
    links['hid'] = links['HindawiLink'].apply(hindawi_id)
    links = links.dropna(subset=['hid']).drop_duplicates('BookName', keep='last').set_index('BookName')
    hid = base['BookName'].astype(str).map(links['hid'].to_dict())
    has_id = hid.notna()
    no_cover = ~base['Cover'].astype(str).str.startswith('http')
    no_read = ~base['ReadLink'].astype(str).str.startswith('http')
    base.loc[has_id & no_cover, 'Cover'] = hid[has_id & no_cover].apply(COVER_URL.format)
    base.loc[has_id & no_read, 'ReadLink'] = hid[has_id & no_read].apply(PDF_URL.format)

    emb = np.array(data['embeddings'])
    cols = ['BookName', 'AuthorName', 'AboutBook', 'Lang', 'Category', 'Cover', 'ReadLink']
    df = base[cols]

    extra = read_list(EXTRA, EXTRA_COLS).dropna(subset=['BookName', 'AboutBook']).copy()
    if len(extra) > 0:
        extra['Lang'] = extra['BookName'].apply(
            lambda t: 'ar' if re.search(r'[\u0600-\u06FF]', str(t)) else 'en')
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


def show_cover(cover, cat, title, author=''):
    if isinstance(cover, str) and cover.startswith('http'):
        st.image(cover, use_container_width=True)
    else:
        color = CAT_COLORS.get(cat, '#A0826D')
        st.markdown(
            f"<div style='height:240px;background:#F1E2CC;border:6px solid {color};"
            f"border-radius:10px;display:flex;flex-direction:column;align-items:center;"
            f"justify-content:center;text-align:center;padding:14px;color:#3E2A1E'>"
            f"<div style='font-size:18px;font-weight:700'>{escape(title)}</div>"
            f"<div style='margin-top:10px;font-size:14px'>{escape(author)}</div>"
            f"<div style='margin-top:14px;font-size:12px'>{escape(cat)}</div>"
            f"</div>", unsafe_allow_html=True)


def read_button(r):
    # زر قراءة PDF إذا أكو رابط، وإذا ماكو يطلع زر يودّي لمكان البحث عن الكتاب
    link = r['ReadLink']
    if isinstance(link, str) and link.startswith('http'):
        st.link_button("قراءة PDF", link, use_container_width=True)
    else:
        name = str(r['BookName'])
        if r['Lang'] == 'ar':
            url = "https://www.google.com/search?q=" + quote(name + " هنداوي pdf")
        else:
            url = "https://www.gutenberg.org/ebooks/search/?query=" + quote(name)
        st.link_button("ابحث عن الكتاب", url, use_container_width=True)


def book_card(r, borrowed, key, user=None):
    # بطاقة الكتاب: غلاف + اسم + مؤلف + الحالة + (أزرار الاستعارة إذا أعطينا user) + زر القراءة
    name = str(r['BookName'])
    show_cover(r['Cover'], r['Category'], name, str(r['AuthorName']))
    st.markdown(f"**{name}**")
    st.caption(str(r['AuthorName']))
    if name in borrowed:
        st.markdown(":orange[الحالة: مستعار]")
        if user is not None and st.button("أرجع", key=f"r_{key}_{name[:15]}"):
            st.toast(give_back(name))
    else:
        st.markdown(":green[الحالة: متاح]")
        if user is not None and st.button("استعر", key=f"b_{key}_{name[:15]}"):
            if user.strip():
                st.toast(borrow(user.strip(), name))
            else:
                st.toast("اكتب اسم المستخدم أول")
    read_button(r)


def show_grid(rows, borrowed, prefix, user=None, per_row=3):
    rows = rows.reset_index(drop=True)
    for start in range(0, len(rows), per_row):
        cols = st.columns(per_row)
        for j, col in enumerate(cols):
            idx = start + j
            if idx >= len(rows):
                break
            with col:
                book_card(rows.iloc[idx], borrowed, f"{prefix}{idx}", user)


df, embeddings = load_data()
model = load_model()
langs = df['Lang'].tolist()

st.markdown("""
<style>
section[data-testid="stSidebar"] label p {font-size: 22px !important; font-weight: 700;}
section[data-testid="stSidebar"] h2 {font-size: 28px;}
</style>
""", unsafe_allow_html=True)

st.title("المكتبة الذكية")

st.markdown("""
<style>
section[data-testid="stSidebar"] div[role="radiogroup"] > label {margin-bottom: 14px;}
</style>
""", unsafe_allow_html=True)

page = st.sidebar.radio("اختار الصفحة", ["البحث الذكي", "تصفح واستعارة الكتب", "اقترح لي", "إدارة الكتب"])
st.sidebar.markdown("<br><br><br>", unsafe_allow_html=True)
st.sidebar.image("sidebar.png", width=260)

if page == "البحث الذكي":
    st.write("اكتب اسم الكتاب أو موضوعه بالعربي أو الإنكليزي")
    query = st.text_input("موضوع البحث")
    borrowed = set(load_loans()['BookName'].dropna().astype(str))
    if st.button("ابحث") and query:
        q = model.encode([query])
        scores = cosine_similarity(q, embeddings)[0]
        ar = top_k(scores, langs, 'ar', 3)
        en = top_k(scores, langs, 'en', 3)
        st.subheader("كتب عربية")
        show_grid(df.iloc[ar], borrowed, 'sa')
        st.subheader("كتب إنكليزية")
        show_grid(df.iloc[en], borrowed, 'se')
    else:
        # أول ما يدخل الشخص: كتب بأغلفتها
        has_cover = df['Cover'].astype(str).str.startswith('http')
        st.subheader("من كتبنا")
        show_grid(df[has_cover & (df['Lang'] == 'ar')].head(3), borrowed, 'ha')
        show_grid(df[has_cover & (df['Lang'] == 'en')].head(3), borrowed, 'he')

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
    show_grid(view.head(30), borrowed, 'br', user=user)

elif page == "اقترح لي":
    user = st.text_input("اكتب اسم المستخدم")
    if st.button("اقترح لي") and user:
        result = personal_recommend(df, embeddings, user)
        if result is None:
            st.warning("لايوجد لديك استعارات بعد. استعر كتاب أول")
        else:
            st.subheader("كتب مقترحة")
            borrowed = set(load_loans()['BookName'].dropna().astype(str))
            recs = pd.concat([df[df['BookName'].astype(str) == n].head(1) for n, _ in result])
            show_grid(recs, borrowed, 'rc')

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
