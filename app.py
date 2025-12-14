#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import streamlit as st
import pandas as pd
import numpy as np
from ast import literal_eval
import altair as alt

# Kümeleme / boyut indirgeme için
try:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

# --------------------------------------------------
# GENEL AYARLAR
# --------------------------------------------------

st.set_page_config(
    page_title="Kitap Benzerlik ve Müfredat Analizi",
    page_icon="📚",
    layout="wide",
)

BOOK_REPORT_FILE = "book_similarity_report.xlsx"
EMBED_PKL = "AOF_Proje_With_Embeddings.pkl"
EMBED_XLSX = "AOF_Proje_With_Embeddings.xlsx"


# --------------------------------------------------
# DATA YÜKLEME
# --------------------------------------------------

@st.cache_data
def load_book_report(path: str = BOOK_REPORT_FILE):
    """Önceden oluşturulmuş kitap benzerlik raporunu yükler."""
    books = pd.read_excel(path, sheet_name="books")
    sim_matrix = pd.read_excel(path, sheet_name="similarity_matrix", index_col=0)
    top_pairs = pd.read_excel(path, sheet_name="top_pairs")
    per_book_topk = pd.read_excel(path, sheet_name="per_book_topk")

    # Tip düzeltmeleri
    books["book_id"] = books["book_id"].astype(int)
    sim_matrix.index = sim_matrix.index.astype(int)
    sim_matrix.columns = sim_matrix.columns.astype(int)
    top_pairs["book_id_1"] = top_pairs["book_id_1"].astype(int)
    top_pairs["book_id_2"] = top_pairs["book_id_2"].astype(int)
    per_book_topk["book_id"] = per_book_topk["book_id"].astype(int)
    per_book_topk["other_book_id"] = per_book_topk["other_book_id"].astype(int)

    return books, sim_matrix, top_pairs, per_book_topk


@st.cache_data
def load_embeddings():
    """
    Outcome seviyesindeki embedding'leri yükler.
    Önce pkl dener, yoksa xlsx'e bakar.
    """
    df = None

    # Önce pickle
    try:
        df = pd.read_pickle(EMBED_PKL)
    except FileNotFoundError:
        # Sonra Excel
        try:
            df = pd.read_excel(EMBED_XLSX)
            if isinstance(df["embedding"].iloc[0], str):
                df["embedding"] = df["embedding"].apply(literal_eval)
        except FileNotFoundError:
            return None, None

    # Tip düzeltmeleri
    df["book_id"] = df["book_id"].astype(int)
    df["chapter_id"] = df["chapter_id"].astype(int)
    df["outcome_id"] = df["outcome_id"].astype(int)

    # Embedding matrisi
    X = np.vstack(df["embedding"].to_numpy())
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = X / np.clip(norms, 1e-12, None)

    return df, X_norm


@st.cache_data
def compute_book_vectors(df_emb: pd.DataFrame):
    """
    Her kitap için embedding'leri ortalayıp kitap vektörü üretir.
    """
    grouped = (
        df_emb
        .groupby(["book_id", "book"])["embedding"]
        .apply(lambda rows: np.mean(np.vstack(rows.to_numpy()), axis=0))
        .reset_index()
    )
    B = np.vstack(grouped["embedding"].to_numpy())
    norms = np.linalg.norm(B, axis=1, keepdims=True)
    B_norm = B / np.clip(norms, 1e-12, None)
    return grouped, B_norm


# --------------------------------------------------
# ANALİTİK FONKSİYONLAR
# --------------------------------------------------

def get_most_similar(df_emb, X_norm, idx, top_n=10, min_sim=0.5, different_book=False):
    """
    Belirli bir outcome satırına en benzer outcome'ları bulur.
    """
    n_samples = X_norm.shape[0]
    if idx < 0 or idx >= n_samples:
        raise IndexError(f"Geçersiz index: {idx} (0-{n_samples - 1})")

    query_vec = X_norm[idx]
    sims = X_norm @ query_vec

    # Kendisiyle olan benzerliği dışla
    sims[idx] = -1.0

    # Gerekirse aynı kitabı dışla
    if different_book:
        same_book = (df_emb["book_id"] == df_emb.iloc[idx]["book_id"]).to_numpy()
        sims[same_book] = -1.0

    # Eşik uygula
    mask = sims >= min_sim
    candidate_indices = np.where(mask)[0]
    if len(candidate_indices) == 0:
        candidate_indices = np.arange(n_samples)

    order = candidate_indices[np.argsort(sims[candidate_indices])[::-1]]
    top_idx = order[:top_n]

    result = df_emb.iloc[top_idx][
        ["book_id", "book", "chapter_id", "chapter", "outcome_id", "outcome"]
    ].copy()
    result["similarity"] = sims[top_idx]
    result["similarity"] = result["similarity"].round(3)

    query_row = df_emb.iloc[idx][
        ["book_id", "book", "chapter_id", "chapter", "outcome_id", "outcome"]
    ]

    return query_row, result


# --------------------------------------------------
# SAYFALAR
# --------------------------------------------------

def show_overview(books, top_pairs):
    st.markdown("## 📌 Genel Bakış")

    st.write(
        "Bu panel, **öğrenme çıktıları** üzerinden derslerin "
        "birbiriyle ne kadar örtüştüğünü ve programın genel yapısını "
        "görselleştirir. Yönetici için hızlı özet, veri analisti için derin analiz imkanı sağlar."
    )

    col1, col2, col3 = st.columns(3)
    n_books = books["book_id"].nunique()
    total_outcomes = int(books["n_outcomes"].sum())
    avg_outcomes_per_book = total_outcomes / n_books if n_books else 0

    col1.metric("Toplam ders sayısı", n_books)
    col2.metric("Toplam öğrenme çıktısı", total_outcomes)
    col3.metric("Ders başına ortalama LÇ", f"{avg_outcomes_per_book:.1f}")

    st.markdown("### 📚 En yoğun 10 ders (öğrenme çıktısı sayısına göre)")
    top_books = books.sort_values("n_outcomes", ascending=False).head(10)
    chart_data = top_books.set_index("book")["n_outcomes"]
    st.bar_chart(chart_data)

    st.markdown("### 🔁 En çok benzer ilk 10 ders çifti")
    st.caption("Bu tablo, içerik olarak birbirine en çok benzeyen ders çiftlerini gösterir.")
    st.dataframe(top_pairs.sort_values("similarity", ascending=False).head(10),
                 use_container_width=True)


def show_similarity_page(books, sim_matrix, top_pairs):
    st.markdown("## 🔁 Ders–Ders Benzerlikleri")

    st.write(
        "Bu sayfa, derslerin **öğrenme çıktısı içeriklerine göre** birbirine "
        "ne kadar benzediğini gösterir. Yüksek değer = yüksek içerik örtüşmesi."
    )

    mode = st.radio(
        "Hangi ders çiftlerini görmek istiyorsun?",
        ["En çok benzer dersler", "En az benzer dersler"],
        horizontal=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        top_n = st.slider(
            "Gösterilecek ders çifti sayısı",
            min_value=5,
            max_value=50,
            value=15,
            step=5,
        )

    if mode == "En çok benzer dersler":
        with col2:
            min_sim = st.slider(
                "Minimum benzerlik eşiği",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.05,
            )
        df = top_pairs.copy()
        df = df[df["similarity"] >= min_sim]
        df = df.sort_values("similarity", ascending=False).head(top_n)
        title = "📄 En çok benzer ders çiftleri"
    else:
        # En az benzer dersler için threshold yok, direkt en düşük top_n
        with col2:
            st.markdown(
                "<br/>En az benzer dersleri, benzerlik skoruna göre en küçükten "
                "başlayarak listeliyoruz.",
                unsafe_allow_html=True,
            )
        df = top_pairs.copy()
        df = df.sort_values("similarity", ascending=True).head(top_n)
        title = "🧊 En az benzer ders çiftleri"

    st.markdown(f"### {title}")
    st.dataframe(df, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🎯 Seçilen bir dersin diğerlerine göre benzerlik profili")

    book_names = books["book"].tolist()
    selected = st.selectbox("Ders seç:", book_names)
    selected_id = int(books.loc[books["book"] == selected, "book_id"].iloc[0])

    if selected_id not in sim_matrix.index:
        st.warning("Seçilen ders benzerlik matrisinde bulunamadı.")
        return

    row = sim_matrix.loc[selected_id]
    sim_df = pd.DataFrame({"book_id": row.index, "similarity": row.values})
    sim_df["book_id"] = sim_df["book_id"].astype(int)
    sim_df = sim_df.merge(books[["book_id", "book"]], on="book_id", how="left")
    sim_df = sim_df.sort_values("similarity", ascending=False)

    col3, col4 = st.columns([2, 3])
    with col3:
        st.dataframe(sim_df, use_container_width=True)
    with col4:
        st.bar_chart(sim_df.set_index("book")["similarity"])

    st.caption(
        "Yönetici açısından: Bu grafik, seçtiğiniz dersin programda hangi derslerle "
        "içerik olarak en çok veya en az çakıştığını görmenizi sağlar."
    )


def show_book_detail_page(books, per_book_topk, sim_matrix):
    st.markdown("## 📖 Ders Detay Analizi")

    st.write(
        "Tek bir dersi seçip, hem kendi yapısını (bölüm sayısı, LÇ sayısı) "
        "hem de diğer derslerle benzerliğini inceleyebilirsiniz."
    )

    book_names = books["book"].tolist()
    selected = st.selectbox("Bir ders seçin:", book_names)
    row = books[books["book"] == selected].iloc[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Ders ID", int(row["book_id"]))
    col2.metric("Bölüm sayısı", int(row["n_chapters"]))
    col3.metric("Öğrenme çıktısı sayısı", int(row["n_outcomes"]))

    b_id = int(row["book_id"])

    st.markdown("### 🔍 Bu dersin en çok benzediği dersler")

    subset = per_book_topk[per_book_topk["book_id"] == b_id].sort_values("rank")
    if subset.empty:
        st.info("Bu ders için benzer ders bilgisi bulunamadı.")
    else:
        subset = subset.sort_values("similarity", ascending=False)
        st.dataframe(
            subset[["rank", "other_book", "similarity"]],
            use_container_width=True,
        )
        st.bar_chart(subset.set_index("other_book")["similarity"])

    st.markdown("### 🧊 Bu derse en az benzeyen dersler")

    if b_id not in sim_matrix.index:
        st.warning("Benzerlik matrisi içinde bu ders bulunamadı.")
        return

    row_sim = sim_matrix.loc[b_id]
    df_least = (
        pd.DataFrame({"other_book_id": row_sim.index, "similarity": row_sim.values})
        .query("other_book_id != @b_id")
    )
    df_least["other_book_id"] = df_least["other_book_id"].astype(int)
    df_least = df_least.merge(
        books[["book_id", "book"]].rename(columns={"book_id": "other_book_id"}),
        on="other_book_id",
        how="left",
    )

    # Burada 'book' kolonu var, doğrudan onu kullanıyoruz
    df_least = df_least.sort_values("similarity", ascending=True).head(5)

    st.dataframe(
        df_least[["book", "similarity"]].rename(columns={"book": "diğer_ders"}),
        use_container_width=True,
    )
    st.caption(
        "Bu liste, seçilen dersin içerik olarak programdaki hangi derslerden en farklı "
        "olduğunu gösterir (en düşük benzerlik)."
    )


def show_cluster_page(books, df_emb):
    st.markdown("## 🌈 Kümeler & Haritalar")

    st.write(
        "Burada dersleri **benzerlik kümeleri** halinde görüyoruz. "
        "Her nokta bir dersi, renkler ise benzer ders kümelerini temsil eder."
    )

    if df_emb is None:
        st.warning(
            "Kümeleri hesaplamak için embedding içeren dosya "
            "(AOF_Proje_With_Embeddings) bulunamadı."
        )
        return

    if not HAS_SKLEARN:
        st.warning(
            "Bu sayfa için 'scikit-learn' paketi gerekli.\n"
            "Kurmak için terminalde:\n"
            "`pip3 install scikit-learn umap-learn`"
        )
        return

    grouped, B_norm = compute_book_vectors(df_emb)
    merged = grouped.merge(
        books[["book_id", "n_chapters", "n_outcomes"]],
        on="book_id",
        how="left",
    )

    k = st.slider(
        "Kaç küme oluşturulsun?",
        min_value=3,
        max_value=8,
        value=5,
        step=1,
    )

    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(B_norm)
    merged["cluster"] = labels.astype(int)

    # 2D koordinatlar (UMAP varsa onu, yoksa PCA)
    if HAS_UMAP:
        reducer = umap.UMAP(
            n_neighbors=5, min_dist=0.3, metric="cosine", random_state=42
        )
        coords = reducer.fit_transform(B_norm)
        method = "UMAP"
    else:
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(B_norm)
        method = "PCA"

    merged["x"] = coords[:, 0]
    merged["y"] = coords[:, 1]

    st.markdown(f"### 📊 Ders haritası ({method} projeksiyonu)")

    chart = (
        alt.Chart(merged)
        .mark_circle(size=200, stroke="black", strokeWidth=0.5, opacity=0.85)
        .encode(
            x=alt.X("x", axis=alt.Axis(title="Boyut 1")),
            y=alt.Y("y", axis=alt.Axis(title="Boyut 2")),
            color=alt.Color("cluster:N", title="Küme"),
            tooltip=["book", "n_outcomes", "n_chapters", "cluster"],
        )
        .interactive()
    )

    st.altair_chart(chart, use_container_width=True)

    st.markdown("### 🧩 Küme özetleri")
    cluster_summary = (
        merged.groupby("cluster")
        .agg(
            n_books=("book_id", "nunique"),
            total_outcomes=("n_outcomes", "sum"),
        )
        .reset_index()
    )
    cluster_summary["avg_outcomes_per_book"] = (
        cluster_summary["total_outcomes"] / cluster_summary["n_books"]
    ).round(1)

    cluster_summary = cluster_summary.sort_values("n_books", ascending=False)
    st.dataframe(cluster_summary, use_container_width=True)

    st.caption(
        "Veri analisti açısından: Her küme, program içinde aynı temaya hizmet eden ders "
        "gruplarını gösterir (örneğin enerji, çevre politikaları, tarım ekonomisi vb.)."
    )


def show_outcome_similarity_page(df_emb, X_norm):
    st.markdown("## 🎯 Outcome Benzerlik Arama")

    st.write(
        "Seçilen bir öğrenme çıktısına **anlam olarak en yakın diğer çıktıları** "
        "bulmanızı sağlar. Böylece içerik tekrarlarını veya dersler arası uyumu görebilirsiniz."
    )

    if df_emb is None or X_norm is None:
        st.warning(
            "Outcome bazlı benzerlik için embedding içeren dosya "
            "(AOF_Proje_With_Embeddings) bulunamadı."
        )
        return

    books_list = sorted(df_emb["book"].unique().tolist())
    selected_book = st.selectbox("Ders seç:", books_list)
    subset = df_emb[df_emb["book"] == selected_book].copy()

    if subset.empty:
        st.info("Bu ders için outcome bulunamadı.")
        return

    subset = subset.reset_index().rename(columns={"index": "orig_index"})
    subset["secim"] = subset.apply(
        lambda row: f"[{row['orig_index']}] Bölüm {row['chapter_id']} / "
                    f"Çıktı {row['outcome_id']}: "
                    f"{str(row['outcome'])[:70]}"
                    f"{'...' if len(str(row['outcome'])) > 70 else ''}",
        axis=1,
    )

    choice = st.selectbox("Bir öğrenme çıktısı seç:", subset["secim"].tolist())
    row_sel = subset[subset["secim"] == choice].iloc[0]
    idx = int(row_sel["orig_index"])

    col1, col2 = st.columns(2)
    with col1:
        top_n = st.slider(
            "Kaç benzer outcome gösterilsin?",
            min_value=5,
            max_value=30,
            value=10,
            step=1,
        )
    with col2:
        min_sim = st.slider(
            "Minimum benzerlik eşiği",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.05,
        )

    different_book = st.checkbox(
        "Sadece **farklı derslerden** gelen çıktıları göster",
        value=False,
    )

    query_row, results = get_most_similar(
        df_emb,
        X_norm,
        idx,
        top_n=top_n,
        min_sim=min_sim,
        different_book=different_book,
    )

    st.markdown("### Seçilen öğrenme çıktısı")
    st.info(
        f"**Ders:** {query_row['book']}\n\n"
        f"**Bölüm:** {query_row['chapter']} (ID: {query_row['chapter_id']})\n\n"
        f"**Çıktı {query_row['outcome_id']}:** {query_row['outcome']}"
    )

    st.markdown("### En benzer çıktılar")
    st.dataframe(results, use_container_width=True)

    st.caption(
        "Kurum açısından: Bu liste, aynı kazanımı farklı derslerde tekrar tekrar veriyor musunuz, "
        "yoksa kasıtlı bir yatay/dikey uyum mu var, bunu görmenizi sağlar."
    )


def show_threshold_page(top_pairs):
    st.markdown("## 🎚 Eşik Analizi ve Benzerlik Seviyeleri")

    st.write(
        "Ders çiftleri arasındaki benzerliklerin **dağılımını** görüp, "
        "veriye dayalı 'çok yüksek / yüksek / orta / düşük' seviyelerini tanımlıyoruz."
    )

    sims = top_pairs["similarity"]

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Min", f"{sims.min():.2f}")
    col2.metric("Ortalama", f"{sims.mean():.2f}")
    col3.metric("Medyan (Q50)", f"{sims.median():.2f}")
    col4.metric("Q75", f"{sims.quantile(0.75):.2f}")
    col5.metric("Q90", f"{sims.quantile(0.90):.2f}")

    q25 = sims.quantile(0.25)
    q50 = sims.quantile(0.50)
    q75 = sims.quantile(0.75)
    q90 = sims.quantile(0.90)

    st.markdown("### 📊 Benzerlik dağılımı (histogram)")

    hist_df = pd.DataFrame({"similarity": sims})
    hist = (
        alt.Chart(hist_df)
        .mark_bar()
        .encode(
            x=alt.X("similarity:Q", bin=alt.Bin(step=0.05), title="Benzerlik"),
            y=alt.Y("count()", title="Ders çifti sayısı"),
        )
        .properties(height=300)
    )
    st.altair_chart(hist, use_container_width=True)

    st.markdown("### 🔖 Otomatik seviye etiketleri")

    st.write(
        f"""
Verine göre önerilen seviyeler (quantile tabanlı):

- **Çok yüksek benzerlik** ≥ Q90 ≈ {q90:.2f}  
- **Yüksek benzerlik** ≥ Q75 ({q75:.2f}) ve < Q90  
- **Orta** ≥ Q50 ({q50:.2f}) ve < Q75  
- **Düşük** ≥ Q25 ({q25:.2f}) ve < Q50  
- **Çok düşük** < Q25  
"""
    )

    def label_level(s):
        if s >= q90:
            return "Çok yüksek"
        elif s >= q75:
            return "Yüksek"
        elif s >= q50:
            return "Orta"
        elif s >= q25:
            return "Düşük"
        else:
            return "Çok düşük"

    df_levels = top_pairs.copy()
    df_levels["level"] = df_levels["similarity"].apply(label_level)

    summary = df_levels.groupby("level")["similarity"].agg(
        count="count",
        avg="mean",
    ).reset_index()
    summary["avg"] = summary["avg"].round(3)

    st.markdown("### 📌 Seviye bazında kaç ders çifti var?")
    st.dataframe(summary, use_container_width=True)

    st.markdown("### 🔍 Belirli bir seviyedeki ders çiftlerini incele")
    level_choice = st.selectbox(
        "Seviye seç:",
        ["Çok yüksek", "Yüksek", "Orta", "Düşük", "Çok düşük"],
    )

    filtered = df_levels[df_levels["level"] == level_choice]
    filtered = filtered.sort_values(
        "similarity",
        ascending=(level_choice in ["Düşük", "Çok düşük"]),
    )

    st.dataframe(filtered.head(30), use_container_width=True)

    st.caption(
        "Kurum açısından: Örneğin 'Çok yüksek' seviyesindeki ders çiftleri, "
        "içerik olarak neredeyse aynı konuları kapsıyor olabilir; bu çiftler "
        "müfredat sadeleştirme veya bilinçli modüler yapı açısından incelenmelidir."
    )


def show_about_page():
    st.markdown("## ℹ️ Uygulama Hakkında")

    st.write(
        """
Bu uygulama, **öğrenme çıktıları (learning outcomes)** üzerinden:

- Derslerin birbirine ne kadar benzediğini,
- Hangi derslerin aynı tematik kümeye düştüğünü,
- Hangi derslerin program içinde özgün kaldığını,
- Tek tek çıktılar bazında içerik tekrarlarını

görmenizi sağlar.

### Kurumun işine nasıl yarar?

- **Müfredat gözden geçirme:**  
  Çok benzer içerikli dersleri tespit edip sadeleştirme / yeniden yapılandırma yapabilirsiniz.

- **Program modüllerini belirleme:**  
  Kümeler, fiilen oluşmuş "modül aileleri" gibidir
  (örneğin enerji & çevre, tarım ekonomisi, bahçe tarımı vb.).

- **Özgün dersleri vurgulama:**  
  Diğer derslerle benzerliği düşük olan dersler, programın benzersiz değer teklifini gösterir.

- **Öğrenme çıktısı uyumu:**  
  Outcome benzerlik ekranı, aynı çıktının farklı derslerde dağılımını görmeye yardım eder.

### Veri analisti bu panele nasıl bakar?

- **Genel Bakış:** veri kalitesi, dağılımlar, yoğunluk  
- **Benzerlik Matrisi / Top Pairs:** içerik örtüşmesi, redundancy analizi  
- **Clustering:** feature space içinde doğal gruplaşma, tema çıkarımı  
- **Outcome Benzerliği:** yüksek benzerlikli çiftler üzerinden mikro seviye analiz

Hem teknik hem yönetsel kararları desteklemek için, veri bilimci dilini sade bir arayüzle sunuyoruz.
        """
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    st.title("📚 Kitap Benzerlik ve Müfredat Analizi")
    st.caption(
        "Öğrenme çıktıları üzerinden dersler arası benzerlik, kümelenme ve içerik tekrar analiz paneli."
    )

    try:
        books, sim_matrix, top_pairs, per_book_topk = load_book_report()
    except Exception as e:
        st.error(f"`{BOOK_REPORT_FILE}` dosyası okunurken hata oluştu: {e}")
        st.stop()

    df_emb, X_norm = load_embeddings()

    with st.sidebar:
        st.header("🔎 Navigasyon")
        page = st.radio(
            "Sayfa seç:",
            [
                "Genel Bakış",
                "Ders Benzerlikleri",
                "Ders Detay Analizi",
                "Kümeler & Haritalar",
                "Outcome Benzerliği",
                "Eşik Analizi",
                "Uygulama Hakkında",
            ],
        )
        st.markdown("---")
        st.markdown(
            "💡 **İpucu:** Önce *Genel Bakış*, sonra *Ders Benzerlikleri* ve "
            "*Kümeler & Haritalar* sayfalarına göz atman iyi olur."
        )

    if page == "Genel Bakış":
        show_overview(books, top_pairs)
    elif page == "Ders Benzerlikleri":
        show_similarity_page(books, sim_matrix, top_pairs)
    elif page == "Ders Detay Analizi":
        show_book_detail_page(books, per_book_topk, sim_matrix)
    elif page == "Kümeler & Haritalar":
        show_cluster_page(books, df_emb)
    elif page == "Outcome Benzerliği":
        show_outcome_similarity_page(df_emb, X_norm)
    elif page == "Eşik Analizi":
        show_threshold_page(top_pairs)
    elif page == "Uygulama Hakkında":
        show_about_page()


if __name__ == "__main__":
    main()
