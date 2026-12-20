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
EXTRA_COLS = ['BookName', 'AuthorName', 'AboutBook', 'Category']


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
    df = base[cols]

    extra = read_list(EXTRA, EXTRA_COLS).dropna(subset=['BookName', 'AboutBook']).copy()
    if len(extra) > 0:
        extra['Lang'] = extra['BookName'].apply(
            lambda t: 'ar' if re.search(r'[\u0600-\u06FF]', str(t)) else 'en')
        extra['Category'] = extra['Category'].fillna('أخرى')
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

section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: #EBD9BD;
    border: 1px solid #D9BF9A;
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 18px;
    font-weight: 600;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: #D9BF9A;
    border-color: #8B5E3C;
}
</style>
""", unsafe_allow_html=True)

page = st.sidebar.radio("اختار الصفحة", ["البحث الذكي", "تصفح واستعارة الكتب", "اقترح لي", "إدارة الكتب"])
st.sidebar.markdown("<br><br><br>", unsafe_allow_html=True)
st.sidebar.image("sidebar.png", use_container_width=True)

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

elif page == "تصفح واستعارة الكتب":
    cat = st.selectbox("اختار القسم", sorted(df['Category'].unique()))
    books = df[df['Category'] == cat]
    if len(books) == 0:
        st.info("لايوجد كتب في هذا القسم")
    else:
        title = st.selectbox("اختار الكتاب", books['BookName'].astype(str).tolist())
        row = books[books['BookName'].astype(str) == title].iloc[0]
        st.subheader(title)
        st.write(f"**المؤلف:** {row['AuthorName']}")
        st.write(str(row['AboutBook']))
        borrowed = set(load_loans()['BookName'].dropna().astype(str))
        st.write("**الحالة:** مستعار" if title in borrowed else "**الحالة:** متاح")
        user = st.text_input("اسم المستخدم")
        col1, col2 = st.columns(2)
        if col1.button("استعر"):
            if user:
                st.success(borrow(user, title))
            else:
                st.warning("اكتب اسم المستخدم أول")
        if col2.button("أرجع"):
            st.success(give_back(title))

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
