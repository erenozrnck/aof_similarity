#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
book_similarity_report.py

Ne yapar?
- AOF_Proje_With_Embeddings.pkl varsa onu, yoksa AOF_Proje_With_Embeddings.xlsx dosyasını okur
- Kitap bazında embedding'leri ortalama alarak "kitap vektörü" üretir
- Tüm kitaplar arasındaki cosine similarity matrisini hesaplar
- 4 sheet'li bir Excel raporu oluşturur:
    1) books
    2) similarity_matrix
    3) top_pairs
    4) per_book_topk
"""

import sys
from ast import literal_eval

import numpy as np
import pandas as pd

DATA_PKL = "AOF_Proje_With_Embeddings.pkl"
DATA_XLSX = "AOF_Proje_With_Embeddings.xlsx"
OUTPUT_XLSX = "book_similarity_report.xlsx"


def load_df():
    """Embedding'li DataFrame'i yükle (pickle tercih, yoksa excel)."""
    df = None

    # 1) Önce pickle dene (en sorunsuz format)
    try:
        print(f"'{DATA_PKL}' dosyası okunuyor...")
        df = pd.read_pickle(DATA_PKL)
    except FileNotFoundError:
        print(f"'{DATA_PKL}' bulunamadı, Excel deneniyor...")

    # 2) Excel dene
    if df is None:
        try:
            print(f"'{DATA_XLSX}' dosyası okunuyor...")
            df = pd.read_excel(DATA_XLSX)

            # embedding sütunu string ise listeye çevir
            if isinstance(df["embedding"].iloc[0], str):
                print("embedding sütunu string, listeye dönüştürülüyor (literal_eval)...")
                df["embedding"] = df["embedding"].apply(literal_eval)
        except FileNotFoundError:
            print(
                f"HATA: '{DATA_PKL}' ya da '{DATA_XLSX}' dosyası bulunamadı. "
                "Bu script ile aynı klasöre embedding'li dosyayı koymalısın."
            )
            sys.exit(1)

    # Bazı temel kontroller
    required_cols = {"book_id", "book", "chapter_id", "outcome_id", "outcome", "embedding"}
    missing = required_cols - set(df.columns)
    if missing:
        print("HATA: Aşağıdaki zorunlu sütunlar eksik:", missing)
        sys.exit(1)

    print(f"Toplam satır sayısı: {len(df)}")
    print(f"Toplam kitap sayısı: {df['book_id'].nunique()}")
    return df


def compute_book_vectors(df):
    """
    Her kitap için embedding'leri ortalayıp kitap vektörü üret.
    """
    print("Kitap bazında embedding vektörleri (ortalama) hesaplanıyor...")

    # book_id -> ortalama embedding
    book_vectors = df.groupby("book_id")["embedding"].apply(
        lambda rows: np.mean(np.vstack(rows.to_numpy()), axis=0)
    )

    book_ids = book_vectors.index.to_list()
    B = np.vstack(book_vectors.to_numpy())  # (n_books, dim)

    # L2 normalize
    norms = np.linalg.norm(B, axis=1, keepdims=True)
    B_norm = B / norms

    print(f"Kitap sayısı: {len(book_ids)}, embedding boyutu: {B.shape[1]}")

    # book_id -> book adı sözlüğü
    book_name_lookup = df.groupby("book_id")["book"].first().to_dict()

    return book_ids, B_norm, book_name_lookup


def build_books_summary(df):
    """
    books sheet'i için özet tablo üret.
    """
    print("Kitap özeti (books sheet) hazırlanıyor...")

    grouped = df.groupby(["book_id", "book"])
    summary = grouped.agg(
        n_chapters=("chapter_id", "nunique"),
        n_outcomes=("outcome_id", "count"),
    ).reset_index()

    summary["avg_outcomes_per_chapter"] = (
        summary["n_outcomes"] / summary["n_chapters"]
    )

    # Kolon sırası
    summary = summary[
        ["book_id", "book", "n_chapters", "n_outcomes", "avg_outcomes_per_chapter"]
    ]

    # Yuvarlama
    summary["avg_outcomes_per_chapter"] = summary["avg_outcomes_per_chapter"].round(2)
    return summary


def build_similarity_matrix(book_ids, B_norm):
    """
    similarity_matrix sheet'i için kitap-kitap benzerlik matrisi üret.
    """
    print("Kitaplar arası cosine similarity matrisi hesaplanıyor...")
    sim_matrix = B_norm @ B_norm.T  # (n_books, n_books)

    sim_df = pd.DataFrame(sim_matrix, index=book_ids, columns=book_ids)
    sim_df.index.name = "book_id"
    return sim_df


def build_top_pairs(book_ids, sim_matrix, book_name_lookup):
    """
    top_pairs sheet'i için kitap çiftleri ve benzerlikleri.
    """
    print("En benzer kitap çiftleri (top_pairs) hazırlanıyor...")

    rows = []
    n = len(book_ids)
    for i in range(n):
        for j in range(i + 1, n):  # üst üçgen (i < j)
            rows.append(
                {
                    "book_id_1": book_ids[i],
                    "book_1": book_name_lookup[book_ids[i]],
                    "book_id_2": book_ids[j],
                    "book_2": book_name_lookup[book_ids[j]],
                    "similarity": sim_matrix[i, j],
                }
            )

    pairs_df = pd.DataFrame(rows)
    pairs_df["similarity"] = pairs_df["similarity"].round(3)
    pairs_df = pairs_df.sort_values("similarity", ascending=False).reset_index(drop=True)
    return pairs_df


def build_per_book_topk(book_ids, sim_matrix, book_name_lookup, top_k=5):
    """
    per_book_topk sheet'i için, her kitap için en çok benzediği K kitap.
    """
    print(f"Her kitap için en benzer {top_k} kitap (per_book_topk) hazırlanıyor...")

    rows = []
    n = len(book_ids)

    for i, bid in enumerate(book_ids):
        sims = sim_matrix[i].copy()
        sims[i] = -1.0  # kendisiyle olanı dışarı at

        order = np.argsort(sims)[::-1]  # büyükten küçüğe
        top_idx = [idx for idx in order if sims[idx] > 0][:top_k]

        for rank, j in enumerate(top_idx, start=1):
            rows.append(
                {
                    "book_id": bid,
                    "book": book_name_lookup[bid],
                    "rank": rank,
                    "other_book_id": book_ids[j],
                    "other_book": book_name_lookup[book_ids[j]],
                    "similarity": round(float(sims[j]), 3),
                }
            )

    per_book_df = pd.DataFrame(rows)
    return per_book_df


def main():
    df = load_df()

    # Kitap özet sheet'i
    books_summary = build_books_summary(df)

    # Kitap embedding'leri ve benzerlik matrisi
    book_ids, B_norm, book_name_lookup = compute_book_vectors(df)
    sim_matrix = B_norm @ B_norm.T
    sim_df = build_similarity_matrix(book_ids, B_norm)
    top_pairs_df = build_top_pairs(book_ids, sim_matrix, book_name_lookup)
    per_book_df = build_per_book_topk(book_ids, sim_matrix, book_name_lookup, top_k=5)

    # Excel'e yazma
    print(f"Rapor Excel dosyasına yazılıyor: {OUTPUT_XLSX}")
    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        books_summary.to_excel(writer, sheet_name="books", index=False)
        sim_df.to_excel(writer, sheet_name="similarity_matrix")
        top_pairs_df.to_excel(writer, sheet_name="top_pairs", index=False)
        per_book_df.to_excel(writer, sheet_name="per_book_topk", index=False)

    print("İşlem tamamlandı ✅")


if __name__ == "__main__":
    main()
