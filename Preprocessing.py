import pandas as pd
import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from tqdm import tqdm


nltk.download('punkt')
nltk.download('punkt_tab')


factory_stopword = StopWordRemoverFactory()
stopword_remover = factory_stopword.create_stop_word_remover()

factory_stemmer = StemmerFactory()
stemmer = factory_stemmer.create_stemmer()


tqdm.pandas()

def extract_ner(text):
    text_str = str(text)
    
    
    pola_tanggal = r'\b\d{1,2}\s(?:Januari|Februari|Maret|April|Mei|Juni|Juli|Agustus|September|Oktober|November|Desember)\s\d{4}\b'
    tanggal_ditemukan = re.findall(pola_tanggal, text_str, re.IGNORECASE)
    
    
    pola_hakim = r'(?i)(?:Hakim\sKetua|Hakim\sAnggota|Hakim\sTunggal|Majelis\sHakim|Susunan\sMajelis)[\s]*[:\n]*[\s]+([A-Z][a-zA-Z\s\.,\']+)'
    hakim_ditemukan = re.findall(pola_hakim, text_str)
    
    
    pola_pihak = r'(?i)(?:Terdakwa|Penggugat|Tergugat|Pemohon|Termohon)[\s]*(?:I|II|III|IV|V)?[\s]*[:\n]*[\s]+([A-Z][a-zA-Z\s\.,\']+)'
    pihak_ditemukan = re.findall(pola_pihak, text_str)
    
    
    return {
        'tanggal': ", ".join(list(set(tanggal_ditemukan))),
        'hakim': ", ".join(list(set([h.strip() for h in hakim_ditemukan if len(h.strip()) > 3]))),
        'pihak_berperkara': ", ".join(list(set([p.strip() for p in pihak_ditemukan if len(p.strip()) > 3])))
    }

def to_lowercase(text):
    return str(text).lower()

def clean_text(text):
    
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_text(text):
    sentences = sent_tokenize(text)
    words = []
    for sentence in sentences:
        words.extend(word_tokenize(sentence))
    return " ".join(words)

def remove_stopwords(text):
    return stopword_remover.remove(text)

def stemming_text(text):
    return stemmer.stem(text)

def main():
    print("Mulai membaca dataset_gabungan.csv...")
    try:
        df = pd.read_csv('dataset_gabungan.csv')
    except FileNotFoundError:
        print("Error: File dataset_gabungan.csv tidak ditemukan!")
        return

    nama_kolom_teks = 'teks' 
    
    if nama_kolom_teks not in df.columns:
        print(f"Error: Kolom '{nama_kolom_teks}' tidak ada di file CSV. Kolom yang ada: {df.columns.tolist()}")
        return

    
    print("Mengekstrak NER (Tanggal, Hakim, Pihak Berperkara)...")
    df['NER_Data'] = df[nama_kolom_teks].progress_apply(extract_ner)
    
    
    df['tanggal_perkara'] = df['NER_Data'].apply(lambda x: x['tanggal'])
    df['nama_hakim'] = df['NER_Data'].apply(lambda x: x['hakim'])
    df['pihak_berperkara'] = df['NER_Data'].apply(lambda x: x['pihak_berperkara']) 
    
    df = df.drop(columns=['NER_Data']) 

    
    print("Melakukan Lowercasing...")
    df['teks_bersih'] = df[nama_kolom_teks].progress_apply(to_lowercase)

    print("Melakukan Sentence & Word Tokenization...")
    df['teks_bersih'] = df['teks_bersih'].progress_apply(tokenize_text)

    print("Melakukan Data Cleaning (Hapus tanda baca & angka)...")
    df['teks_bersih'] = df['teks_bersih'].progress_apply(clean_text)

    print("Melakukan Stop Word Removal (Sastrawi)...")
    df['teks_bersih'] = df['teks_bersih'].progress_apply(remove_stopwords)

    print("Melakukan Stemming (Sastrawi)... Proses paling berat, silakan ditinggal istirahat.")
    df['teks_bersih'] = df['teks_bersih'].progress_apply(stemming_text)

    
    df.to_csv('dataset_bersih_v2.csv', index=False)
    print("Selesai! Data bersih berhasil disimpan di dataset_bersih_v2.csv")

if __name__ == '__main__':
    main()