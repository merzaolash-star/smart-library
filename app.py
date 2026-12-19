import os
import re
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

LOANS = 'loans.csv'
DATA = 'books_model.pkl'
EXTRA = 'extra_books.csv'
DELETED = 'deleted_books.csv'
EXTRA_COLS = ['BookName', 'AuthorName', 'AboutBook', 'Category', 'CoverURL', 'PdfURL']

# --- تنسيق CSS خفيف لتكبير خط الشريط الجانبي وتنظيم البطاقات بدون تغيير الهوية ---
st.set_page_config(page_title="المكتبة الذكية", layout="wide")
st.markdown("""
<style>
    /* اتجاه عربي عام */
    .main, [data-testid="stSidebar"] {
        direction: rtl;
        text-align: right;
    }
    /* تكبير كتابات أزرار الشريط الجانبي */
    [data-testid="stSidebar"] .stRadio label p {
        font-size: 1.15rem !important;
        font-weight: 600 !important;
        padding: 4px 0;
    }
    [data-testid="stSidebar"] .stRadio > label {
        font-size: 1.1rem !important;
        font-weight: 700 !important;
        margin-bottom: 8px;
    }
    /* تنسيق بطاقات الكتب */
    .book-card {
        background: rgba(255, 255, 255, 0.55);
        border: 1px solid rgba(160, 130, 100, 0.25);
        border-radius: 12px;
        padding: 10px;
        margin-bottom: 12px;
        text-align: center;
    }
    .status-available {
        background-color: #e6f2e6;
        color: #2d6a2d;
        padding: 3px 10px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 0.9rem;
        display: inline-block;
        margin: 6px 0;
    }
    .status-borrowed {
        background-color: #fae8d4;
        color: #9c5a1a;
        padding: 3px 10px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 0.9rem;
        display: inline-block;
        margin: 6px 0;
    }
</style>
""", unsafe_allow_html=True)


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
        df = pd.read_csv(path)
        for c in cols:
            if c not in df.columns:
                df[c] = ''
        return df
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
    if 'CoverURL' not in base.columns:
        base['CoverURL'] = ''
    if 'PdfURL' not in base.columns:
        base['PdfURL'] = ''

    emb = np.array(data['embeddings'])
    cols = ['BookName', 'AuthorName', 'AboutBook', 'Lang', 'Category', 'CoverURL', 'PdfURL']
    df = base[cols]

    extra = read_list(EXTRA, EXTRA_COLS).dropna(subset=['BookName', 'AboutBook']).copy()
    if len(extra) > 0:
        extra['Lang'] = extra['BookName'].apply(
            lambda t: 'ar' if re.search(r'[\u0600-\u06FF]', str(t)) else 'en')
        extra['Category'] = extra['Category'].fillna('أخرى')
        extra['CoverURL'] = extra['CoverURL'].fillna('')
        extra['PdfURL'] = extra['PdfURL'].fillna('')
        new_emb = load_model().encode(extra['AboutBook'].astype(str).tolist())
        df = pd.concat([df, extra[cols]], ignore_index=True)
        emb = np.vstack([emb, np.array(new_emb)])

    deleted = set(read_list(DELETED, ['BookName'])['BookName'].astype(str))
    keep = ~df['BookName'].astype(str).isin(deleted).values
    return df[keep].reset_index(drop=True), emb[keep]


def load_loans():
    if os.path.exists(LOANS):
        return pd.read_csv(LOANS)
    return pd.DataFrame(columns=['user', 'BookName', 'borrowed_at'])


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


def add_book(name, author, about, cat, cover_url='', pdf_url=''):
    if cat == 'تلقائي':
        cat = classify({'BookName': name, 'AboutBook': about})
    extra = read_list(EXTRA, EXTRA_COLS)
    new = pd.DataFrame([{
        'BookName': name,
        'AuthorName': author,
        'AboutBook': about,
        'Category': cat,
        'CoverURL': cover_url,
        'PdfURL': pdf_url
    }])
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
    return 'تم الحذف بنجاح'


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


def render_book_card(row, borrowed_set, key_prefix="card", show_borrow_btn=False, user_name=""):
    """دالة لعرض بطاقة الكتاب بالغلاف والحالة وزر قراءة PDF"""
    title = str(row['BookName'])
    author = str(row['AuthorName'])
    cover = str(row.get('CoverURL', '')).strip()
    pdf_url = str(row.get('PdfURL', '')).strip()
    is_borrowed = title in borrowed_set

    # صورة افتراضية في حال لم يُضف رابط غلاف بعد
    default_cover = "https://via.placeholder.com/200x290/e8d5c0/5c4033?text=Book+Cover"
    img_src = cover if cover.startswith("http") else default_cover

    with st.container(border=True):
        st.image(img_src, use_container_width=True)
        st.markdown(f"**{title}**")
        st.caption(f"{author}")

        if is_borrowed:
            st.markdown('<span class="status-borrowed">الحالة: مستعار</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-available">الحالة: متاح</span>', unsafe_allow_html=True)

        if pdf_url.startswith("http"):
            st.link_button("📄 قراءة PDF", pdf_url, use_container_width=True)
        else:
            st.button("📄 لا يوجد رابط PDF", disabled=True, key=f"{key_prefix}_nopdf_{title}", use_container_width=True)

        if show_borrow_btn:
            if not is_borrowed:
                if st.button("استعارة الكتاب", key=f"{key_prefix}_borrow_{title}", use_container_width=True):
                    if user_name.strip():
                        st.success(borrow(user_name.strip(), title))
                        st.rerun()
                    else:
                        st.warning("اكتب اسم المستخدم أولاً")
            else:
                if st.button("إرجاع الكتاب", key=f"{key_prefix}_return_{title}", use_container_width=True):
                    st.success(give_back(title))
                    st.rerun()


# --- تحميل البيانات والموديل ---
df, embeddings = load_data()
model = load_model()
langs = df['Lang'].tolist()
borrowed_books = set(load_loans()['BookName'].dropna().astype(str))

st.title("المكتبة الذكية")
page = st.sidebar.radio("اختار الصفحة", ["البحث الذكي", "تصفح واستعارة الكتب", "اقترح لي", "إدارة الكتب"])

if page == "البحث الذكي":
    st.write("اكتب اسم الكتاب أو موضوعه بالعربي أو الإنكليزي")
    query = st.text_input("موضوع البحث")
    if st.button("ابحث") and query:
        q = model.encode([query])
        scores = cosine_similarity(q, embeddings)[0]
        ar = top_k(scores, langs, 'ar', 3)
        en = top_k(scores, langs, 'en', 3)
        st.subheader("كتب عربية")
        for i in ar:
            st.write(f"**{df.iloc[i]['BookName']}** — {df.iloc[i]['AuthorName']} | تشابه: {round(float(scores[i]), 2)}")
        st.subheader("كتب إنكليزية")
        for i in en:
            st.write(f"**{df.iloc[i]['BookName']}** — {df.iloc[i]['AuthorName']} | تشابه: {round(float(scores[i]), 2)}")

    # عرض سريع لعدد من الكتب بالأغلفة أسفل شريط البحث (مثل التمثيل)
    st.divider()
    st.subheader("تصفح الكتب المتوفرة")
    sample_books = df.head(4)
    cols = st.columns(4)
    for idx, (_, row) in enumerate(sample_books.iterrows()):
        with cols[idx % 4]:
            render_book_card(row, borrowed_books, key_prefix=f"home_{idx}")

elif page == "تصفح واستعارة الكتب":
    cat = st.selectbox("اختار القسم", ['الكل'] + sorted(df['Category'].unique()))
    user = st.text_input("اسم المستخدم (مطلوب للاستعارة)")

    books = df if cat == 'الكل' else df[df['Category'] == cat]
    if len(books) == 0:
        st.info("لايوجد كتب في هذا القسم")
    else:
        st.caption(f"عدد الكتب: {len(books)} (نعرض أول 12 كتاباً لتسريع التصفح)")
        shown = books.head(12)
        cols = st.columns(4)
        for idx, (_, row) in enumerate(shown.iterrows()):
            with cols[idx % 4]:
                render_book_card(row, borrowed_books, key_prefix=f"browse_{idx}", show_borrow_btn=True, user_name=user)

elif page == "اقترح لي":
    user = st.text_input("اكتب اسم المستخدم")
    if st.button("اقترح لي") and user:
        result = personal_recommend(df, embeddings, user)
        if result is None:
            st.warning("لايوجد لديك استعارات بعد. استعر كتاب أول")
        else:
            st.subheader("كتب مقترحة")
            for name, author in result:
                st.write(f"**{name}** — {author}")

else:
    st.subheader("إضافة كتاب")
    new_name = st.text_input("اسم الكتاب")
    new_author = st.text_input("المؤلف")
    new_about = st.text_area("الوصف ")
    new_cat = st.selectbox("القسم", ['تلقائي'] + sorted(df['Category'].unique()))
    new_cover = st.text_input("رابط صورة الغلاف (اختياري - رابط مباشر ينتهي بـ jpg/png)")
    new_pdf = st.text_input("رابط ملف الكتاب PDF (اختياري)")

    if st.button("أضف الكتاب"):
        if not (new_name.strip() and new_author.strip() and new_about.strip()):
            st.warning("املأ خانات الاسم والمؤلف والوصف")
        elif new_name.strip() in set(df['BookName'].astype(str)):
            st.warning("هذا الكتاب موجود بالمكتبة")
        else:
            st.success(add_book(new_name.strip(), new_author.strip(), new_about.strip(), new_cat, new_cover.strip(), new_pdf.strip()))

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
