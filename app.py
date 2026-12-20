import os
import re
import base64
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
EXTRA_COLS = ['BookName', 'AuthorName', 'AboutBook', 'Category']
COVERS_DIR = 'covers'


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
    base['Lang'] = ['ar' if i < 1000 else 'en' for i in range(len(base))]
    base['Category'] = base.apply(classify, axis=1)
    emb = np.array(data['embeddings'])
    cols = ['BookName', 'AuthorName', 'AboutBook', 'Lang', 'Category']
    for opt_col in ['pdf_url', 'PdfUrl', 'PDF_URL', 'cover_url', 'CoverUrl']:
        if opt_col in base.columns and opt_col not in cols:
            cols.append(opt_col)
    df = base[cols].copy()

    extra = read_list(EXTRA, EXTRA_COLS).dropna(subset=['BookName', 'AboutBook']).copy()
    if len(extra) > 0:
        extra['Lang'] = extra['BookName'].apply(
            lambda t: 'ar' if re.search(r'[\u0600-\u06FF]', str(t)) else 'en')
        extra['Category'] = extra['Category'].fillna('أخرى')
        new_emb = load_model().encode(extra['AboutBook'].astype(str).tolist())
        df = pd.concat([df, extra], ignore_index=True)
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


def get_pdf_url(row):
    for col in ('pdf_url', 'PdfUrl', 'PDF_URL'):
        if col in row.index and pd.notna(row[col]):
            url = str(row[col]).strip()
            if url.startswith(('http://', 'https://')):
                return url
    return None


def get_cover_image(row):
    title = str(row.get('BookName', ''))
    author = str(row.get('AuthorName', ''))
    category = str(row.get('Category', 'أخرى'))

    for col in ('cover_url', 'CoverUrl'):
        if col in row.index and pd.notna(row[col]):
            url = str(row[col]).strip()
            if url.startswith(('http://', 'https://')):
                return url

    safe_name = re.sub(r'[\\/*?:"<>|]', '_', title).strip()
    for ext in ('.png', '.jpg', '.jpeg', '.webp'):
        p = os.path.join(COVERS_DIR, safe_name + ext)
        if os.path.exists(p):
            return p

    short_title = title[:26]
    short_author = author[:24]
    short_cat = category[:16]
    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="220" height="310" viewBox="0 0 220 310">
      <rect width="220" height="310" rx="12" fill="#e8d6be"/>
      <rect x="12" y="12" width="196" height="286" rx="8" fill="#f7efe3" stroke="#b99b76" stroke-width="2"/>
      <rect x="24" y="28" width="100" height="24" rx="6" fill="#d9be9c"/>
      <text x="74" y="45" font-size="11" font-family="Arial, sans-serif" fill="#4a3525" text-anchor="middle">{short_cat}</text>
      <text x="110" y="138" font-size="15" font-weight="bold" font-family="Arial, sans-serif" fill="#3a281a" text-anchor="middle">{short_title}</text>
      <line x1="45" y1="168" x2="175" y2="168" stroke="#c8ad8b" stroke-width="1.5"/>
      <text x="110" y="200" font-size="12" font-family="Arial, sans-serif" fill="#6b513b" text-anchor="middle">{short_author}</text>
      <text x="110" y="278" font-size="11" font-family="Arial, sans-serif" fill="#8a6c52" text-anchor="middle">المكتبة الذكية</text>
    </svg>
    """.strip()
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode('utf-8')).decode()


def render_book_card(row, borrowed_set, key_prefix, score=None, user_name=""):
    title = str(row['BookName'])
    author = str(row['AuthorName'])
    about = str(row.get('AboutBook', ''))
    is_borrowed = title in borrowed_set
    pdf_url = get_pdf_url(row)

    with st.container(border=True):
        img_col, info_col = st.columns([1, 3.2])
        with img_col:
            st.image(get_cover_image(row), use_container_width=True)
        with info_col:
            st.markdown(f"### {title}")
            status_text = "الحالة: **مستعار**" if is_borrowed else "الحالة: **متاح**"
            if score is not None:
                st.caption(f"{status_text}  |  المؤلف: {author}  |  تشابه: {round(float(score), 2)}")
            else:
                st.caption(f"{status_text}  |  المؤلف: {author}")
            if about:
                st.write(about[:220] + ("..." if len(about) > 220 else ""))

            btn_cols = st.columns([1.2, 1.2, 2.6])
            with btn_cols[0]:
                if st.button("استعارة", key=f"borrow_{key_prefix}", disabled=is_borrowed):
                    active_user = (user_name or st.session_state.get("borrow_user", "")).strip()
                    if not active_user:
                        st.warning("اكتب اسم المستخدم أول")
                    else:
                        msg = borrow(active_user, title)
                        if msg == 'تمت الاستعارة':
                            st.success(msg)
                            st.rerun()
                        else:
                            st.info(msg)
            with btn_cols[1]:
                if pdf_url:
                    st.link_button("قراءة PDF", pdf_url)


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
st.sidebar.image("sidebar.png", use_container_width=True)

borrowed_set = set(load_loans()['BookName'].dropna().astype(str)) if os.path.exists(LOANS) else set()

if page == "البحث الذكي":
    st.write("اكتب اسم الكتاب أو موضوعه بالعربي أو الإنكليزي")
    query = st.text_input("موضوع البحث")
    borrow_user = st.text_input("اسم المستخدم (للاستعارة المباشرة)", key="borrow_user")
    if st.button("ابحث") and query:
        q = model.encode([query])
        scores = cosine_similarity(q, embeddings)[0]
        ar = top_k(scores, langs, 'ar', 3)
        en = top_k(scores, langs, 'en', 3)
        st.subheader("كتب عربية")
        for idx_pos, i in enumerate(ar):
            render_book_card(
                df.iloc[i], borrowed_set, f"ar_{idx_pos}_{i}",
                score=scores[i], user_name=borrow_user
            )
        st.subheader("كتب إنكليزية")
        for idx_pos, i in enumerate(en):
            render_book_card(
                df.iloc[i], borrowed_set, f"en_{idx_pos}_{i}",
                score=scores[i], user_name=borrow_user
            )

elif page == "تصفح واستعارة الكتب":
    cat = st.selectbox("اختار القسم", sorted(df['Category'].unique()))
    books = df[df['Category'] == cat]
    if len(books) == 0:
        st.info("لايوجد كتب في هذا القسم")
    else:
        title = st.selectbox("اختار الكتاب", books['BookName'].astype(str).tolist())
        row = books[books['BookName'].astype(str) == title].iloc[0]
        user = st.text_input("اسم المستخدم", key="borrow_user")
        render_book_card(row, borrowed_set, f"browse_{cat}_{title}", user_name=user)
        col1, col2 = st.columns(2)
        if col1.button("استعر", key="browse_borrow_main"):
            if user:
                st.success(borrow(user, title))
                st.rerun()
            else:
                st.warning("اكتب اسم المستخدم أول")
        if col2.button("أرجع", key="browse_return_main"):
            st.success(give_back(title))
            st.rerun()

elif page == "اقترح لي":
    user = st.text_input("اكتب اسم المستخدم", key="borrow_user")
    if st.button("اقترح لي") and user:
        result = personal_recommend(df, embeddings, user)
        if result is None:
            st.warning("لايوجد لديك استعارات بعد. استعر كتاب أول")
        else:
            st.subheader("كتب مقترحة")
            for idx_pos, (name, author) in enumerate(result):
                matched = df[df['BookName'].astype(str) == name]
                row = matched.iloc[0] if len(matched) > 0 else pd.Series({
                    'BookName': name, 'AuthorName': author, 'AboutBook': '', 'Category': 'أخرى'
                })
                render_book_card(row, borrowed_set, f"rec_{idx_pos}_{name}", user_name=user)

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
            to_delete = st.selectbox("اختار الكتاب الذي تريد حذفة", found['BookName'].astype(str).tolist()[:50])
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
