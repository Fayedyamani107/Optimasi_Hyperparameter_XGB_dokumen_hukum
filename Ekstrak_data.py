import os
import pandas as pd
from pypdf import PdfReader


FOLDER_UTAMA = 'Data_PDF'


kategori_folder = {
    'Perdata': 'Perdata',
    'Pidana': 'Pidana'
}

data_kumpulan = []

print("=== MEMULAI EKSTRAKSI PDF KE CSV ===")


for nama_folder, label_kategori in kategori_folder.items():
    path_folder = os.path.join(FOLDER_UTAMA, nama_folder)
    
    
    if not os.path.exists(path_folder):
        print(f"Peringatan: Folder '{path_folder}' tidak ditemukan! Lewati...")
        continue
        
    
    daftar_file = [f for f in os.listdir(path_folder) if f.lower().endswith('.pdf')]
    print(f"\nMemproses folder '{nama_folder}' ({len(daftar_file)} file PDF ditemukan)...")
    
    
    for idx, file_name in enumerate(daftar_file, 1):
        path_pdf_lengkap = os.path.join(path_folder, file_name)
        teks_dokumen = ""
        
        try:
            reader = PdfReader(path_pdf_lengkap)
            
            for page in reader.pages:
                teks_halaman = page.extract_text()
                if teks_halaman:
                    teks_halaman = teks_halaman.replace('\n', ' ') 
                    teks_dokumen += teks_halaman + " "
            
            
            data_kumpulan.append({
                'nama_file': file_name,
                'teks': teks_dokumen,
                'label': label_kategori
            })
            
            print(f"  [{idx}/{len(daftar_file)}] Sukses ekstrak: {file_name}")
            
        except Exception as e:
            print(f"  [{idx}/{len(daftar_file)}] Gagal baca {file_name}. Error: {e}")


df = pd.DataFrame(data_kumpulan)


output_csv = 'dataset_gabungan.csv'
df.to_csv(output_csv, index=False, encoding='utf-8')

print("\n" + "="*50)
print(f"SELESAI! Total {len(df)} dokumen berhasil digabung.")
print(f"File CSV tersimpan dengan nama: '{output_csv}'")
print("="*50)