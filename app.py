
import sys
import os
from datetime import datetime

# =============================
# إعداد المسارات (Windows / Docker)
# =============================
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import streamlit as st

# =============================
# استيراد نظام RAG والإعدادات
# =============================
try:
    from src.rag_system import MedicalRAGSystem
    from config.config import INTERFACE_CONFIG
except ModuleNotFoundError:
    from rag_system import MedicalRAGSystem
    from config.config import INTERFACE_CONFIG

# =============================
# إعداد صفحة Streamlit
# =============================
st.set_page_config(
    page_title=INTERFACE_CONFIG.get("title", "المساعد الطبي الذكي"),
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================
# CSS لدعم العربية (RTL)
# =============================
st.markdown("""
<style>
    html, body, [class*="css"]  {
        direction: rtl;
        text-align: right;
        font-family: "Segoe UI", Tahoma, Arial;
    }
    .answer-box {
        background-color: #f0f7ff;
        padding: 20px;
        border-radius: 10px;
        border-right: 5px solid #0066cc;
        margin-top: 15px;
    }
    .source-box {
        background-color: #fafafa;
        padding: 12px;
        border-radius: 8px;
        border-right: 4px solid #28a745;
        margin-bottom: 10px;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 8px;
        border-right: 5px solid #ffc107;
        margin: 15px 0;
    }
</style>
""", unsafe_allow_html=True)

# =============================
# تحميل نظام RAG (مرة واحدة)
# =============================
@st.cache_resource(show_spinner=False)
def load_rag():
    return MedicalRAGSystem()

if "rag" not in st.session_state:
    with st.spinner("🔄 جاري تحميل النظام الطبي..."):
        st.session_state.rag = load_rag()

if "history" not in st.session_state:
    st.session_state.history = []

# =============================
# واجهة المستخدم
# =============================
st.title("🏥 " + INTERFACE_CONFIG.get("title", "المساعد الطبي الذكي"))
st.markdown(f"**{INTERFACE_CONFIG.get('description', '')}**")

st.markdown("""
<div class="warning-box">
⚠️ <strong>تنبيه طبي:</strong>
هذا النظام يقدم معلومات طبية عامة فقط ولا يُغني عن استشارة الطبيب المختص.
</div>
""", unsafe_allow_html=True)

# =============================
# الشريط الجانبي
# =============================
with st.sidebar:
    st.header("📊 حالة النظام")
    st.success("النظام يعمل بنجاح")

    try:
        count = st.session_state.rag.collection.count()
        st.metric("عدد المراجع الطبية", f"{count:,}")
    except Exception:
        pass

    st.divider()

    if st.button("🗑️ مسح سجل الأسئلة"):
        st.session_state.history.clear()
        st.rerun()

# =============================
# نموذج السؤال
# =============================
with st.form("question_form", clear_on_submit=True):
    question = st.text_area(
        "🩺 اكتب سؤالك الطبي هنا:",
        height=120,
        placeholder="مثال: أعاني من ألم مستمر في البطن..."
    )
    submit = st.form_submit_button("🔍 الحصول على الإجابة")

# =============================
# معالجة السؤال
# =============================
if submit and question.strip():
    with st.spinner("🤖 جاري تحليل السؤال والإجابة..."):
        try:
            result = st.session_state.rag.query(question.strip())

            # حفظ في السجل
            st.session_state.history.append({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "question": question,
                "answer": result["answer"]
            })

            # عرض الإجابة
            st.markdown(f"""
            <div class="answer-box">
                <h3>💬 الإجابة:</h3>
                <p>{result["answer"]}</p>
            </div>
            """, unsafe_allow_html=True)

            # عرض المصادر
            if result.get("sources"):
                st.subheader("📚 المراجع الطبية المستخدمة")
                for i, doc in enumerate(result["sources"], 1):
                    meta = doc.get("metadata", {})
                    st.markdown(f"""
                    <div class="source-box">
                        <strong>المصدر {i}</strong><br>
                        <strong>التصنيف:</strong> {meta.get("category", "غير محدد")}<br>
                        <strong>السؤال:</strong> {meta.get("question", "")}
                    </div>
                    """, unsafe_allow_html=True)

        except UnicodeEncodeError:
            st.error("❌ خطأ ترميز (Unicode). تأكدي من تشغيل Python 3.8+ والواجهة عبر UTF-8.")
        except Exception as e:
            st.error(f"❌ حدث خطأ غير متوقع: {str(e)}")

# =============================
# سجل الأسئلة
# =============================
if st.session_state.history:
    st.divider()
    st.subheader("🕘 سجل الجلسة")
    for item in reversed(st.session_state.history[-5:]):
        st.markdown(f"""
        **⏱ {item['time']}**  
        **السؤال:** {item['question']}  
        **الإجابة:** {item['answer']}
        ---
        """)

st.caption("© 2025 المساعد الطبي الذكي – يعمل محليًا عبر Ollama و Streamlit")
