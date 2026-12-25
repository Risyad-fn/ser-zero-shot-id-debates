import os
import glob
import csv

# Pemetaan kode emosi pada dataset RAVDESS
emotion_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

def load_ravdess_data(dataset_path):
    """
    Membaca semua file audio dari dataset RAVDESS dan menyimpannya dalam List of Dictionaries.
    """
    data_list = []
    
    # Mencari semua file .wav di dalam dataset_path beserta subfoldernya
    search_pattern = os.path.join(dataset_path, "**", "*.wav")
    wav_files = glob.glob(search_pattern, recursive=True)
    
    for file_path in wav_files:
        # Mengambil nama file dari path
        file_name = os.path.basename(file_path)
        
        # Ekstrak label emosi dari nama file RAVDESS
        # Format nama file: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
        # Contoh: 03-01-06-01-02-01-12.wav (Emosi ada di index ke-2 setelah dipisah dengan '-')
        try:
            name_parts = file_name.split('.')[0].split('-')
            emotion_code = name_parts[2]
            emotion_label = emotion_map.get(emotion_code, 'unknown')
            actor = name_parts[6]
            gender = "female" if int(actor) % 2 == 0 else "male"
        except IndexError:
            # Jika ada file yang tidak sesuai format standar
            emotion_label = 'unknown'
            gender = 'unknown'
            actor = 'unknown'
        
        # Filter emosi yang diinginkan
        allowed_emotions = ['neutral', 'happy', 'sad', 'angry']
        
        if emotion_label in allowed_emotions:
            # Simpan ke dalam list dictionary
            data_list.append({
                'File_Name': file_name,
                'File_Path': file_path,
                'Emotion': emotion_label,
                'Gender': gender,
                'Actor': f"Actor_{actor}"
            })
        
    return data_list

if __name__ == "__main__":
    # Tentukan path folder RAVDESS
    RAVDESS_PATH = r"C:\Users\Risyad\Documents\teze\Eksperimen_Jurnal\Dataset_Asli\Ravdess"
    
    print(f"Mencari file audio di: {RAVDESS_PATH}")
    
    # Memanggil fungsi untuk memuat data
    dataset_list = load_ravdess_data(RAVDESS_PATH)
    
    # Menampilkan informasi dataset
    print(f"\nTotal file yang ditemukan: {len(dataset_list)}")
    
    if len(dataset_list) > 0:
        # Menghitung dan menampilkan jumlah data setiap emosi
        from collections import Counter
        emotion_counts = Counter([data['Emotion'] for data in dataset_list])
        print("\nJumlah Data per Emosi:")
        for emosi, jumlah in emotion_counts.items():
            print(f"- {emosi}: {jumlah}")
            
        print("\n5 Data Pertama:")
        for data in dataset_list[:5]:
            print(data)
            
        # Menyimpan List ke file CSV sebagai alternatif DataFrame
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_csv = os.path.join(script_dir, "ravdess_metadata.csv")
        
        # Kita ambil nama kolom dari keys dictionary pertama
        fieldnames = dataset_list[0].keys()
        
        with open(output_csv, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for row in dataset_list:
                writer.writerow(row)
                
        print(f"\nMetadata berhasil disimpan ke '{output_csv}'")
        
        # Opsional: Jika pandas terinstall, Anda bisa mengubah List menjadi DataFrame:
        # import pandas as pd
        # df = pd.DataFrame(dataset_list)
        # print(df.head())
    else:
        print("\nTidak ada file .wav yang ditemukan. Pastikan path dataset sudah benar.")
