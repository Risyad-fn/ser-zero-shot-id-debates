import os
import glob
import csv
from collections import Counter

# Pemetaan kode emosi pada dataset INESCO
emotion_map = {
    'h': 'happy',
    'a': 'angry',
    's': 'sad',
}

# Pemetaan kode pembicara ke gender pada dataset INESCO
speaker_gender_map = {
    'mdpa': 'male',
    'mbaz': 'male',
    'fyat': 'female',
    'fcim': 'female',
}


def load_inesco_data(dataset_path):
    """Membaca semua file audio dari dataset INESCO dan mengekstrak metadata."""
    data_list = []
    search_pattern = os.path.join(dataset_path, "**", "*.wav")
    wav_files = sorted(glob.glob(search_pattern, recursive=True))

    for file_path in wav_files:
        file_name = os.path.basename(file_path)
        stem = os.path.splitext(file_name)[0]

        # Format nama file: <speaker>_<emotion_code><sentence_number>.wav (contoh: mdpa_a250.wav)
        try:
            speaker, code_part = stem.split('_', 1)
            emotion_code = code_part[0]
            emotion_label = emotion_map.get(emotion_code, 'unknown')
            gender = speaker_gender_map.get(speaker, 'unknown')
        except (ValueError, IndexError):
            speaker = 'unknown'
            emotion_label = 'unknown'
            gender = 'unknown'

        data_list.append({
            'File_Name': file_name,
            'File_Path': file_path,
            'Emotion': emotion_label,
            'Gender': gender,
            'Actor': speaker,
        })

    return data_list


if __name__ == "__main__":
    INESCO_PATH = r"C:\Users\Risyad\Documents\teze\Eksperimen_Jurnal\Dataset_Asli\INESCO_Dataset_Indonesian\INESCO_Dataset"

    print(f"Mencari file audio di: {INESCO_PATH}")
    dataset_list = load_inesco_data(INESCO_PATH)
    print(f"\nTotal file yang ditemukan: {len(dataset_list)}")

    if dataset_list:
        emotion_counts = Counter(data['Emotion'] for data in dataset_list)
        print("\nJumlah Data per Emosi:")
        for emosi, jumlah in emotion_counts.items():
            print(f"- {emosi}: {jumlah}")

        print("\n5 Data Pertama:")
        for data in dataset_list[:5]:
            print(data)

        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_csv = os.path.join(script_dir, "inesco_metadata.csv")

        fieldnames = dataset_list[0].keys()
        with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(dataset_list)

        print(f"\nMetadata berhasil disimpan ke '{output_csv}'")
    else:
        print("\nTidak ada file .wav yang ditemukan. Pastikan path dataset sudah benar.")
