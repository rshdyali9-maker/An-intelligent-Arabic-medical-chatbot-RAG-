"""
نظام RAG الطبي المتكامل
الإصدار: 2.1 (مصحح بالكامل)
الإصلاحات: حل تداخل علامات الاقتباس، صمام أمان DEBUG_MODE، دعم GPU
"""

import os
import sys
from typing import List, Dict
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer, CrossEncoder
import subprocess
import time
from pathlib import Path
import torch

# إضافة مسار المجلد الرئيسي للتمكن من الوصول لملف الإعدادات
sys.path.append(str(Path(__file__).resolve().parent.parent))

try:
    from config.config import *
except ImportError:
    print("⚠️ تحذير: لم يتم العثور على config.config، سيتم استخدام الإعدادات الافتراضية.")
    DEBUG_MODE = True
    CHROMADB_PATH = "./data/chromadb"
    COLLECTION_NAME = "medical_knowledge"
    EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    LLM_CONFIG = {"model_name": "gemma3:1b"}

# صمام أمان لضمان تعريف DEBUG_MODE
if 'DEBUG_MODE' not in globals():
    DEBUG_MODE = True

class MedicalRAGSystem:
    """نظام RAG للمساعد الطبي الذكي مع دعم Chunking و GPU"""
    
    def __init__(self):
        """تهيئة النظام وتحميل النماذج"""
        print("\n🚀 جاري تهيئة نظام RAG الطبي (GPU)...")

        # تحديد الجهاز المستخدم (كرت الشاشة أو المعالج)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"   • الجهاز المستخدم: {self.device}")

        # 1. تحميل نموذج التضمين (Embedding Model)
        print(f"   • تحميل نموذج التضمين: {EMBEDDING_MODEL}")
        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device=self.device
        )

        # 2. تحميل نموذج إعادة الترتيب (ReRanker)
        print(f"   • تحميل ReRanker: {RERANKER_CONFIG['model_name']}")
        self.reranker = CrossEncoder(
            RERANKER_CONFIG['model_name'],
            device=self.device
        )

        # 3. الاتصال بقاعدة البيانات الشعاعية (ChromaDB)
        print(f"   • الاتصال بقاعدة البيانات: {CHROMADB_PATH}")
        self.client = chromadb.PersistentClient(
            path=str(CHROMADB_PATH),
            settings=Settings(anonymized_telemetry=False)
        )

        try:
            self.collection = self.client.get_collection(name=COLLECTION_NAME)
            count = self.collection.count()
            
            if count == 0:
                print(f"   ⚠️ تحذير: قاعدة البيانات فارغة! شغل build_vectordb.py أولاً.")
                self.collection = None
            else:
                print(f"   • قاعدة البيانات جاهزة: {count:,} شريحة طبية.")
                
        except Exception as e:
            print(f"   ❌ خطأ في الوصول للقاعدة: {e}")
            self.collection = None

        self.model_name = LLM_CONFIG.get("model_name", "gemma3:1b")
        print("✓ تم تهيئة النظام بنجاح!\n")

    def retrieve_chunks(self, query: str, top_k: int = None) -> List[Dict]:
        """استرجاع الشرائح ذات الصلة من ChromaDB"""
        if self.collection is None or not query.strip():
            return []

        if top_k is None:
            top_k = RETRIEVAL_CONFIG.get('top_k_initial', 20)

        try:
            if DEBUG_MODE:
                print(f"   🔄 تحويل الاستعلام لمتجهات (Embedding)...")
            
            # تحويل النص إلى متجه عددي
            query_embedding = self.embedding_model.encode(
                query,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True
            ).tolist()

            # البحث في ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )

            chunks = []
            if results['documents'] and results['documents'][0]:
                for i in range(len(results['documents'][0])):
                    chunks.append({
                        'id': results['ids'][0][i],
                        'content': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i] if 'distances' in results else None
                    })
            
            if DEBUG_MODE:
                print(f"   ✓ تم استخراج {len(chunks)} شريحة أولية.")
            return chunks
            
        except Exception as e:
            print(f"   ❌ خطأ استرجاع: {e}")
            return []

    def rerank_chunks(self, query: str, chunks: List[Dict], top_k: int = None) -> List[Dict]:
        """تصفية وإعادة ترتيب النتائج باستخدام Cross-Encoder"""
        if not chunks:
            return []

        if top_k is None:
            top_k = RETRIEVAL_CONFIG.get('top_k_final', 5)

        try:
            if DEBUG_MODE:
                print(f"   🔄 إعادة ترتيب الشرائح (Re-Ranking)...")

            # تجهيز أزواج (السؤال، الشريحة) للنموذج
            pairs = [[query, chunk['content']] for chunk in chunks]
            scores = self.reranker.predict(pairs, batch_size=32)

            for chunk, score in zip(chunks, scores):
                chunk['rerank_score'] = float(score)

            # الترتيب من الأعلى درجة إلى الأقل
            chunks.sort(key=lambda x: x['rerank_score'], reverse=True)
            
            # طباعة أفضل النتائج (تم إصلاح تداخل علامات الاقتباس هنا)
            if DEBUG_MODE:
                top_3_scores = [f"{c['rerank_score']:.3f}" for c in chunks[:3]]
                print(f"   🎯 أفضل 3 نتائج بعد الترتيب: {top_3_scores}")
            
            return chunks[:top_k]
            
        except Exception as e:
            print(f"   ❌ خطأ إعادة ترتيب: {e}")
            return chunks[:top_k]

    def generate_answer(self, query: str, context_chunks: List[Dict]) -> Dict:
        """إرسال السياق والسؤال إلى نموذج Ollama لتوليد الإجابة"""
        if not context_chunks:
            return {
                'answer': "عذراً، لا توجد معلومات كافية في المراجع المتاحة.",
                'sources': []
            }
        
        # تحضير السياق من الشرائح المسترجعة
        context_text = "\n\n".join([f"[مصدر {i+1}]: {c['content']}" for i, c in enumerate(context_chunks)])
        full_prompt = SYSTEM_PROMPT.format(context=context_text, question=query)

        try:
            if DEBUG_MODE:
                print(f"   🤖 جاري توليد الإجابة عبر {self.model_name}...")

            process = subprocess.Popen(
                ["ollama", "run", self.model_name],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8"
            )
            stdout, stderr = process.communicate(input=full_prompt, timeout=120)

            if process.returncode != 0:
                return {'answer': f"خطأ في Ollama: {stderr}", 'sources': []}

            return {
                'answer': stdout.strip(),
                'sources': context_chunks
            }
            
        except Exception as e:
            return {'answer': f"خطأ توليد: {str(e)}", 'sources': []}

    def query(self, question: str) -> Dict:
        """الدالة الرئيسية لإدارة دورة حياة الـ RAG"""
        start_time = time.time()
        
        # 1. الاسترجاع
        retrieved = self.retrieve_chunks(question)
        
        # 2. إعادة الترتيب
        reranked = self.rerank_chunks(question, retrieved)
        
        # 3. التوليد
        result = self.generate_answer(question, reranked)
        
        result['processing_time'] = time.time() - start_time
        return result

# اختبار النظام عند تشغيل الملف مباشرة
if __name__ == "__main__":
    rag = MedicalRAGSystem()
    if rag.collection:
        test_res = rag.query("ما هي أعراض الأنفلونزا؟")
        print(f"\n📝 الإجابة النهائية:\n{test_res['answer']}")