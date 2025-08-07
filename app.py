import os
import requests
import json
import time
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from sentence_transformers import SentenceTransformer
import gradio as gr

# --- Konfigurasi Global ---
HF_API_KEY = os.environ.get("HF_API_KEY")
if not HF_API_KEY:
    raise EnvironmentError("Error: HF_API_KEY environment variable not set. Please set it before running.")

API_URL_GEMMA = "https://api-inference.huggingface.co/models/google/gemma-3-27b-it/v1/chat/completions"
HEADERS_GEMMA = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Content-Type": "application/json"
}

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
N_RESULTS = 5
TEMPERATURE = 0.7
MAX_TOKENS = 800
COLLECTION_NAME = "dokumen_pdf_rag"

# --- Embedding Function ---

class RealEmbeddingFunction(EmbeddingFunction):
    """
    Menghasilkan embedding semantik dengan SentenceTransformer.
    """
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        dummy_emb = self.model.encode(["test"])
        self._embedding_dimension = dummy_emb.shape[1]
        print(f"Embedding model '{model_name}' loaded with dimension {self._embedding_dimension}.")

    def __call__(self, input_texts: Documents) -> Embeddings:
        return self.model.encode(input_texts, convert_to_numpy=True).tolist()

    @property
    def embedding_dimension(self):
        return self._embedding_dimension


# --- Fungsi Query ke Gemma ---

def query_gemma(prompt):
    """
    Mengirim prompt ke API Google Gemma, mengembalikan jawaban teks.
    """
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "Anda adalah asisten yang membantu. Gunakan konteks yang diberikan untuk menjawab pertanyaan dengan lengkap dan akurat. Jika konteks tidak cukup atau tidak relevan, katakan demikian."}]},
        {"role": "user", "content": [{"type": "text", "text": prompt}]}
    ]

    payload = {
        "messages": messages,
        "model": "google/gemma-3-27b-it",
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS
    }

    try:
        response = requests.post(API_URL_GEMMA, headers=HEADERS_GEMMA, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()
        choices = result.get("choices", [])
        if choices and "message" in choices[0] and "content" in choices[0]["message"]:
            return choices[0]["message"]["content"]
        else:
            print(f"Invalid response structure: {json.dumps(result, indent=2)}")
            return "Tidak dapat mengekstrak jawaban dari respons API. Struktur tidak sesuai."
    except requests.exceptions.Timeout:
        return "Error: Permintaan ke API Gemma timeout."
    except requests.exceptions.RequestException as e:
        return f"Error saat berkomunikasi dengan API Gemma: {e}"
    except json.JSONDecodeError:
        return "Error saat memproses respons API Gemma: Format JSON tidak valid."
    except Exception as e:
        return f"Error tidak terduga saat query Gemma: {e}"


# --- Fungsi Ekstraksi dan Pemrosesan Teks PDF ---

def extract_text_from_pdf(pdf_path):
    """
    Mengekstrak teks dari file PDF.
    """
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for i, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            except Exception as e:
                print(f"Error ekstrak halaman {i+1}: {e}")
                continue
        if not text.strip():
            return "Tidak dapat mengekstrak teks dari PDF. Mungkin dienkripsi atau format tak didukung."
        return text
    except Exception as e:
        return f"Error saat membaca PDF: {e}"

def split_text_to_chunks(text):
    """
    Memecah teks panjang menjadi potongan kecil untuk embedding.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True,
    )
    try:
        return splitter.split_text(text)
    except Exception:
        return [text]


# --- Class untuk Kelola Vector DB dan Query ---

class PDFRAGChatbot:
    def __init__(self):
        self.collection = None
        self.loaded_pdf_path = None
        self.embedding_function = RealEmbeddingFunction()

        # Inisialisasi Chroma client
        self.client = chromadb.Client()

    def create_or_get_collection(self, pdf_path, chunks):
        if self.loaded_pdf_path == pdf_path and self.collection:
            print(f"Memakai koleksi vektor yang sudah ada untuk: {pdf_path}")
            return self.collection

        try:
            try:
                self.client.delete_collection(name=COLLECTION_NAME)
                print(f"Koleksi '{COLLECTION_NAME}' lama dihapus.")
            except Exception:
                pass

            self.collection = self.client.create_collection(
                name=COLLECTION_NAME,
                embedding_function=self.embedding_function
            )

            documents, metadatas, ids = [], [], []
            for i, chunk in enumerate(chunks):
                if chunk.strip():
                    documents.append(chunk)
                    metadatas.append({"source": f"chunk_{i}_pdf_{os.path.basename(pdf_path)}"})
                    ids.append(f"id_{os.path.basename(pdf_path)}_{i}")

            if documents:
                self.collection.add(documents=documents, metadatas=metadatas, ids=ids)
                print(f"{len(documents)} chunks ditambahkan ke koleksi.")

            self.loaded_pdf_path = pdf_path
            return self.collection
        except Exception as e:
            print(f"Error membuat koleksi: {e}")
            return None

    def get_relevant_context(self, query, n_results=N_RESULTS):
        if not self.collection:
            return "Error: Database vector belum diinisialisasi."
        try:
            count = self.collection.count()
            if count == 0:
                return "Dokumen kosong atau database vektor tidak berisi data."

            n = min(n_results, count)
            if n <= 0:
                return "Tidak ada item dalam database vektor untuk dicari."

            results = self.collection.query(query_texts=[query], n_results=n)
            docs = results.get("documents", [])
            if docs and docs[0]:
                return "\n\n---\n\n".join(docs[0])
            else:
                return "Tidak menemukan konteks yang relevan dalam dokumen."
        except Exception as e:
            print(f"Error mencari konteks: {e}")
            return "Terjadi error saat mencari informasi relevan di dokumen."

    def answer_question(self, query):
        context = self.get_relevant_context(query)
        if context.startswith("Error") or "Tidak menemukan konteks" in context or "Dokumen kosong" in context:
            return f"{context}. Tidak bisa menjawab tanpa konteks dokumen."

        prompt = f"""Berikut adalah konteks yang diambil dari dokumen:
--- KONTEKS DOKUMEN ---
{context}
--- AKHIR KONTEKS DOKUMEN ---

Pertanyaan pengguna: {query}

Berdasarkan HANYA pada konteks dokumen yang diberikan di atas, jawablah pertanyaan pengguna.
Jika informasi tidak ada dalam konteks, katakan bahwa informasi tidak ditemukan.
Jangan pakai pengetahuan lain di luar konteks. Berikan jawaban lengkap dan akurat sesuai konteks.
Jawaban:"""
        return query_gemma(prompt)


# --- Fungsi Utama untuk Gradio ---

chatbot = PDFRAGChatbot()
current_pdf_path = None

def process_pdf_and_ask(file_obj, question):
    global chatbot, current_pdf_path

    if not file_obj:
        return "Silakan unggah file PDF terlebih dahulu."
    if not question.strip():
        return "Silakan masukkan pertanyaan terlebih dahulu."

    pdf_path = file_obj.name

    start_time = time.time()

    if pdf_path != current_pdf_path or chatbot.collection is None:
        text = extract_text_from_pdf(pdf_path)
        if text.startswith("Error") or text.startswith("Tidak dapat"):
            return text
        chunks = split_text_to_chunks(text)
        if not chunks:
            return "Gagal memecah teks dokumen menjadi potongan kecil."

        chatbot.create_or_get_collection(pdf_path, chunks)
        current_pdf_path = pdf_path

    answer = chatbot.answer_question(question)

    elapsed = time.time() - start_time
    print(f"Waktu proses: {elapsed:.2f} detik")

    return answer


# --- Antarmuka Gradio ---

iface = gr.Interface(
    fn=process_pdf_and_ask,
    inputs=[
        gr.File(label="Unggah Dokumen PDF", file_types=[".pdf"]),
        gr.Textbox(label="Pertanyaan", placeholder="Tanyakan sesuatu tentang isi dokumen...", lines=3)
    ],
    outputs=gr.Textbox(label="Jawaban dari Dokumen", lines=15, show_copy_button=True),
    title="Chatbot RAG dengan PDF dan Google Gemma",
    description="Unggah dokumen PDF dan ajukan pertanyaan. Sistem menjawab menggunakan model Google Gemma berdasarkan isi dokumen.",
    allow_flagging="never"
)

if __name__ == "__main__":
    print("Memulai aplikasi Chatbot RAG dengan Gradio...")
    iface.launch(share=False)
