#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
aof_similarity.py

Kullanım:
    python3 aof_similarity.py

Ne yapar?
    - AOF_Proje_With_Embeddings.pkl varsa onu, yoksa AOF_Proje_With_Embeddings.xlsx dosyasını okur
    - 'embedding' sütunundan NumPy matrisi oluşturur
    - Cosine similarity ile seçtiğin bir satıra en benzer outcome'ları listeler
"""

import sys

# --- Gerekli kütüphaneler ---
try:
    import pandas as pd
except ImportError:
    print("HATA: Bu script için 'pandas' gerekli.")
    print("Kurmak için:")
    print("    python3 -m pip install pandas")
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    print("HATA: Bu script için 'numpy' gerekli.")
    print("Kurmak için:")
    print("    python3 -m pip install numpy")
    sys.exit(1)

from ast import literal_eval

DATA_PKL = "AOF_Proje_With_Embeddings.pkl"
DATA_XLSX = "AOF_Proje_With_Embeddings.xlsx"


def load_data():
    """Embedding'li DataFrame'i ve normalize edilmiş embedding matrisini yükler."""
    df = None

    # Önce pickle dene (en sağlıklı format)
    try:
        print(f"'{DATA_PKL}' dosyası okunuyor...")
        df = pd.read_pickle(DATA_PKL)
    except FileNotFoundError:
        print(f"'{DATA_PKL}' bulunamadı, Excel deneniyor...")

    if df is None:
        try:
            print(f"'{DATA_XLSX}' dosyası okunuyor...")
            df = pd.read_excel(DATA_XLSX)

            # Excel'de embedding sütunu string olmuş olabilir, listeye çevir
            if isinstance(df["embedding"].iloc[0], str):
                print("embedding sütunu string, listeye dönüştürülüyor...")
                df["embedding"] = df["embedding"].apply(literal_eval)

        except FileNotFoundError:
            print(f"HATA: '{DATA_PKL}' ya da '{DATA_XLSX}' dosyası bulunamadı.")
            print("Bu script'in olduğu klasöre embedding'li dosyayı koymalısın.")
            sys.exit(1)

    # embedding sütununu NumPy matrisine çevir
    print("Embedding matrisi oluşturuluyor...")
    X = np.vstack(df["embedding"].to_numpy())  # shape: (n_samples, dim)

    # L2 normalize (cosine similarity için)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = X / norms

    print(f"Toplam satır sayısı: {len(df)}")
    print(f"Embedding boyutu   : {X.shape[1]}")
    return df, X_norm


def most_similar(df, X_norm, idx, top_n=10, min_sim=0.5, different_book=False):
    """
    Belirli bir satıra en benzer outcome'ları bulur.

    idx            : df içindeki satır index'i
    top_n          : kaç sonuç istiyorsun
    min_sim        : minimum benzerlik eşiği (0-1 arası)
    different_book : True ise aynı kitaptaki satırları hariç tutar
    """
    n_samples = X_norm.shape[0]

    if idx < 0 or idx >= n_samples:
        raise IndexError(f"Geçersiz index: {idx} (0 ile {n_samples-1} arasında olmalı)")

    query_vec = X_norm[idx]              # (dim,)
    sims = X_norm @ query_vec            # (n_samples,) tüm satırlarla benzerlik

    # Kendisiyle olan benzerliği dışla
    sims[idx] = -1.0

    # Sadece farklı kitaptan istersen
    if different_book:
        same_book_mask = (df["book_id"] == df.iloc[idx]["book_id"]).to_numpy()
        sims[same_book_mask] = -1.0

    # min_sim'den yüksekleri al
    valid_mask = sims >= min_sim
    candidate_indices = np.where(valid_mask)[0]

    # Eşik sonrası hiç kalmazsa, herkesi aday kabul et
    if len(candidate_indices) == 0:
        candidate_indices = np.arange(n_samples)

    # Skora göre sırala (büyükten küçüğe)
    sorted_idx = candidate_indices[np.argsort(sims[candidate_indices])[::-1]]

    # En iyi top_n sonuç
    top_idx = sorted_idx[:top_n]

    # Sonuç DataFrame
    result = df.iloc[top_idx][
        ["book_id", "book", "chapter_id", "chapter", "outcome_id", "outcome"]
    ].copy()
    result["similarity"] = sims[top_idx]
    result["similarity"] = result["similarity"].round(3)

    query_row = df.iloc[idx][
        ["book_id", "book", "chapter_id", "chapter", "outcome_id", "outcome"]
    ]
    query_row.name = idx  # index bilgisini de üzerinde taşısın

    return query_row, result


def main():
    df, X_norm = load_data()

    print("\nBenzerlik bakmak istediğin satır index'ini gir.")
    print(f"(0 ile {len(df)-1} arasında bir sayı. Excel'deki satır index'iyle aynı olmayabilir.)")

    try:
        raw = input("Index (ör: 0): ").strip()
        idx = int(raw)
    except Exception:
        print("Geçersiz giriş, bir tam sayı yazmalısın.")
        sys.exit(1)

    # İstersen aynı kitaptakileri dışlayabilirsin
    diff_book_raw = input("Sadece farklı kitaplardaki benzerleri mi istiyorsun? (y/n, varsayılan: n): ").strip().lower()
    different_book = (diff_book_raw == "y")

    try:
        query_row, result = most_similar(
            df,
            X_norm,
            idx=idx,
            top_n=10,
            min_sim=0.5,
            different_book=different_book,
        )
    except IndexError as e:
        print("Hata:", e)
        sys.exit(1)

    print("\n=== SORGULANAN ÇIKTI ===")
    print(f"[index={query_row.name}] book_id={query_row['book_id']} | chapter_id={query_row['chapter_id']} | outcome_id={query_row['outcome_id']}")
    print(f"Kitap  : {query_row['book']}")
    print(f"Bölüm  : {query_row['chapter']}")
    print(f"Outcome: {query_row['outcome']}")

    print("\n=== EN BENZER OUTCOME'LAR ===")
    # Kolay okunur halde kolonları yeniden sıralayalım
    cols = ["similarity", "book_id", "book", "chapter_id", "chapter", "outcome_id", "outcome"]
    print(result[cols].to_string(index=True))


if __name__ == "__main__":
    main()
