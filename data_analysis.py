"""
تحليل البيانات الطبية الأولي
"""

import pandas as pd
import sys

def analyze_data(file_path):
    """تحليل ملف البيانات الطبية"""
    
    print("=" * 60)
    print("تحليل البيانات الطبية")
    print("=" * 60)
    
    # تحميل البيانات
    print("\n📊 جاري تحميل البيانات...")
    try:
        df = pd.read_excel(file_path, engine='openpyxl')
        print(f"✓ تم تحميل البيانات بنجاح")
    except Exception as e:
        print(f"✗ خطأ في تحميل البيانات: {e}")
        return None
    
    # معلومات أساسية
    print(f"\n📈 معلومات عامة:")
    print(f"   • عدد الصفوف: {len(df):,}")
    print(f"   • عدد الأعمدة: {len(df.columns)}")
    print(f"   • حجم الملف: {file_path}")
    
    # عرض الأعمدة
    print(f"\n📋 الأعمدة المتاحة:")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i}. {col}")
    
    # عرض أول 5 صفوف
    print(f"\n🔍 عينة من البيانات (أول 5 صفوف):")
    print(df.head())
    
    # إحصائيات القيم الفارغة
    print(f"\n❌ القيم الفارغة:")
    null_counts = df.isnull().sum()
    for col, count in null_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   • {col}: {count:,} ({percentage:.2f}%)")
    
    # إحصائيات القيم المكررة
    print(f"\n🔄 القيم المكررة:")
    duplicates = df.duplicated().sum()
    print(f"   • عدد الصفوف المكررة: {duplicates:,} ({(duplicates/len(df)*100):.2f}%)")
    
    # إحصائيات التصنيفات (إذا وجدت)
    if 'Category' in df.columns:
        print(f"\n📂 التصنيفات الطبية:")
        category_counts = df['Category'].value_counts()
        print(f"   • عدد التصنيفات الفريدة: {len(category_counts)}")
        print(f"\n   أكثر 10 تصنيفات:")
        for cat, count in category_counts.head(10).items():
            print(f"      - {cat}: {count:,}")
    
    # إحصائيات طول النصوص
    if 'Question' in df.columns:
        print(f"\n📏 إحصائيات طول الأسئلة:")
        df['question_length'] = df['Question'].astype(str).str.len()
        print(f"   • متوسط الطول: {df['question_length'].mean():.0f} حرف")
        print(f"   • أقصر سؤال: {df['question_length'].min()} حرف")
        print(f"   • أطول سؤال: {df['question_length'].max()} حرف")
    
    if 'Answer' in df.columns:
        print(f"\n📏 إحصائيات طول الإجابات:")
        df['answer_length'] = df['Answer'].astype(str).str.len()
        print(f"   • متوسط الطول: {df['answer_length'].mean():.0f} حرف")
        print(f"   • أقصر إجابة: {df['answer_length'].min()} حرف")
        print(f"   • أطول إجابة: {df['answer_length'].max()} حرف")
    
    print("\n" + "=" * 60)
    
    return df

if __name__ == "__main__":
    file_path = "data/AHD.xlsx"
    df = analyze_data(file_path)
