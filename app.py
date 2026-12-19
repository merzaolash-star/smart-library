import re
import pickle
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

LOANS = '/content/drive/MyDrive/loans.csv'
DATA = '/content/drive/MyDrive/books_model.pkl'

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

@st.cache_resource
def load_model():
    return SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

@st.cache_data
def load_data():
    with open(DATA, 'rb') as f:
        data = pickle.load(f)
    df = data['df'].reset_index(drop=True).copy()
    df['Category'] = df.apply(classify, axis=1)
    return df, data['embeddings']

def load_loans():
    return pd.read_csv(LOANS)

def borrow(user, book):
    loans = load_loans()
    if book in set(loans['BookName'].dropna()):
        return 'الكتاب مستعار حالياً'
    new = pd.DataFrame([{'user': user, 'BookName': book,
                         'borrowed_at': pd.Timestamp.now().strftime('%Y-%m-%d')}])
    pd.concat([loans, new], ignore_index=True).to_csv(LOANS, index=False)
    return 'تمت الاستعارة'

def give_back(book):
    loans = load_loans()
    loans = loans[loans['BookName'] != book]
    loans.to_csv(LOANS, index=False)
    return 'تم الإرجاع'

def personal_recommend(df, embeddings, user, count=5):
    loans = load_loans()
    mine = loans[loans['user'] == user]['BookName'].tolist()
    positions = [i for i in range(len(df)) if df.iloc[i]['BookName'] in mine]
    if not positions:
        return None
    profile = embeddings[positions].mean(axis=0).reshape(1, -1)
    scores = cosine_similarity(profile, embeddings)[0]
    borrowed = set(loans['BookName'].dropna())
    result = []
    seen_authors = set()
    for i in scores.argsort()[::-1]:
        name = df.iloc[i]['BookName']
        author = df.iloc[i]['AuthorName']
        if name in borrowed or author in seen_authors:
            continue
        seen_authors.add(author)
        result.append((name, author))
        if len(result) == count:
            break
    return result

df, embeddings = load_data()
model = load_model()

st.title("المكتبة الذكية")
page = st.sidebar.radio("اختاري الصفحة", ["البحث الذكي", "تصفح واستعارة الكتب", "اقترح لي"])

if page == "البحث الذكي":
    st.write("اكتب موضوع الكتاب بالعربي أو الإنكليزي")
    query = st.text_input("موضوع البحث")
    if st.button("ابحث") and query:
        q = model.encode([query])
        scores = cosine_similarity(q, embeddings)[0]
        ar = sorted(range(0, 1000), key=lambda i: scores[i], reverse=True)[:3]
        en = sorted(range(1000, 2000), key=lambda i: scores[i], reverse=True)[:3]
        st.subheader("كتب عربية")
        for i in ar:
            st.write(f"**{df.iloc[i]['BookName']}** — {df.iloc[i]['AuthorName']} | تشابه: {round(float(scores[i]), 2)}")
        st.subheader("كتب إنكليزية")
        for i in en:
            st.write(f"**{df.iloc[i]['BookName']}** — {df.iloc[i]['AuthorName']} | تشابه: {round(float(scores[i]), 2)}")

elif page == "تصفح واستعارة الكتب":
    cat = st.selectbox("اختاري القسم", sorted(df['Category'].unique()))
    books = df[df['Category'] == cat]
    title = st.selectbox("اختاري الكتاب", books['BookName'].tolist())
    row = books[books['BookName'] == title].iloc[0]
    st.subheader(row['BookName'])
    st.write(f"**المؤلف:** {row['AuthorName']}")
    st.write(row['AboutBook'])
    borrowed = set(load_loans()['BookName'].dropna())
    st.write("**الحالة:** مستعار" if title in borrowed else "**الحالة:** متاح")
    user = st.text_input("اسم المستخدم")
    col1, col2 = st.columns(2)
    if col1.button("استعر"):
        if user:
            st.success(borrow(user, title))
        else:
            st.warning("اكتبي اسم المستخدم أول")
    if col2.button("أرجع"):
        st.success(give_back(title))

else:
    user = st.text_input("اكتبي اسم المستخدم")
    if st.button("اقترح لي") and user:
        result = personal_recommend(df, embeddings, user)
        if result is None:
            st.warning("ما عندج استعارات بعد. استعيري كتاب أول")
        else:
            st.subheader("كتب تناسب ذوقج")
            for name, author in result:
                st.write(f"**{name}** — {author}")
