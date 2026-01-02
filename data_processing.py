"""
معالجة البيانات الطبية وإنشاء قاعدة المعرفة
"""

import pandas as pd
import json
from tqdm import tqdm
from pathlib import Path
import sys

# استيراد التكوين
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.config import DATA_DIR

def clean_text(text):
    """تنظيف النصوص"""
    if pd.isna(text):
        return ""
    text = str(text).strip()
    # إزالة المسافات الزائدة
    text = ' '.join(text.split())
    return text

def process_medical_data(input_file: Path = None, output_file: Path = None):
    """
    معالجة البيانات الطبية وإنشاء مستندات للـ RAG
    
    Args:
        input_file: مسار ملف Excel الأصلي
        output_file: مسار ملف JSON للمخرجات
    """
    
    print("=" * 70)
    print("معالجة البيانات الطبية")
    print("=" * 70)
    
    if input_file is None:
        input_file = DATA_DIR / "AHD.xlsx"
    if output_file is None:
        output_file = DATA_DIR / "processed_documents.json"
    
    # تحميل البيانات
    print(f"\n📊 جاري تحميل البيانات من: {input_file}")
    try:
        df = pd.read_excel(input_file, engine='openpyxl')
    except FileNotFoundError:
        print(f"❌ خطأ: لم يتم العثور على الملف في المسار: {input_file}")
        return []
        
    print(f"✓ تم تحميل {len(df):,} صف")
    
    # تنظيف البيانات
    print("\n🧹 جاري تنظيف البيانات...")
    
    # إزالة الصفوف ذات القيم الفارغة
    initial_count = len(df)
    df = df.dropna(subset=['Question', 'Answer'])
    print(f"   • تم إزالة {initial_count - len(df)} صف يحتوي على قيم فارغة")
    
    # إزالة المكررات
    initial_count = len(df)
    df = df.drop_duplicates(subset=['Question', 'Answer'])
    print(f"   • تم إزالة {initial_count - len(df)} صف مكرر")
    
    # تنظيف النصوص
    print("   • جاري تنظيف النصوص...")
    df['Question'] = df['Question'].apply(clean_text)
    df['Answer'] = df['Answer'].apply(clean_text)
    df['Category'] = df['Category'].apply(clean_text)
    
    # إزالة الصفوف ذات النصوص القصيرة جدًا
    initial_count = len(df)
    df = df[(df['Question'].str.len() >= 5) & (df['Answer'].str.len() >= 5)]
    print(f"   • تم إزالة {initial_count - len(df)} صف يحتوي على نصوص قصيرة جدًا")
    
    print(f"\n✓ عدد الصفوف النهائي: {len(df):,}")
    
    # إنشاء المستندات للـ RAG
    print("\n📝 جاري إنشاء مستندات RAG...")
    documents = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="معالجة الصفوف"):
        document = {
            'id': f"doc_{idx}",
            'question': row['Question'],
            'answer': row['Answer'],
            'category': row['Category'],
            'content': f"التصنيف الطبي: {row['Category']}\n\nالسؤال: {row['Question']}\n\nالإجابة: {row['Answer']}",
            'metadata': {
                'category': row['Category'],
                'question_length': len(row['Question']),
                'answer_length': len(row['Answer'])
            }
        }
        documents.append(document)
    
    # حفظ المستندات
    print(f"\n💾 جاري حفظ {len(documents):,} مستند...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)
    
    print(f"✓ تم حفظ المستندات في: {output_file}")
    
    # إحصائيات نهائية
    print("\n📊 إحصائيات نهائية:")
    print(f"   • إجمالي المستندات: {len(documents):,}")
    print(f"   • عدد التصنيفات: {df['Category'].nunique()}")
    print(f"   • متوسط طول المحتوى: {df['Question'].str.len().mean() + df['Answer'].str.len().mean():.0f} حرف")
    
    # عرض توزيع التصنيفات
    print("\n📂 توزيع التصنيفات (أكثر 10):")
    for cat, count in df['Category'].value_counts().head(10).items():
        print(f"   • {cat}: {count:,}")
    
    print("\n" + "=" * 70)
    print("✓ تمت معالجة البيانات بنجاح!")
    print("=" * 70)
    
    return documents

if __name__ == "__main__":
    documents = process_medical_data()
    
    # عرض عينة من المستندات
    if documents:
        print("\n📄 عينة من المستندات:")
        print(json.dumps(documents[0], ensure_ascii=False, indent=2))
