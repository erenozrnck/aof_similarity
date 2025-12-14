#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import streamlit as st
import pandas as pd
import numpy as np
from ast import literal_eval
import altair as alt
from io import BytesIO

# Optional dependencies
try:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False


# -----------------------------
# CONFIG
# -----------------------------

st.set_page_config(
    page_title="Müfredat Benzerlik Paneli",
    page_icon="📚",
    layout="wide",
)

BOOK_REPORT_FILE = "book_similarity_report.xlsx"
EMBED_PKL = "AOF_Proje_With_Embeddings.pkl"
EMBED_XLSX = "AOF_Proje_With_Embeddings.xlsx"

LEVELS = ["Çok yüksek", "Yüksek", "Orta", "Düşük", "Çok düşük"]


# -----------------------------
# UTILS
# -----------------------------

def to_excel_bytes(sheets: dict) -> bytes:
    """sheets: {sheet_name: dataframe} -> returns xlsx bytes"""
    bio = BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    return bio.getvalue()


def bar_sorted(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    title: str = "",
    ascending: bool = False,
    height: int = 360
):
    """Altair sorted bar chart (ordering by x_col)."""
    order = "ascending" if ascending else "descending"
    tooltip_cols = [c for c in [y_col, x_col] if c in df.columns]
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y(
                f"{y_col}:N",
                sort=alt.SortField(field=x_col, order=order),
                title="",
            ),
            x=alt.X(f"{x_col}:Q", title=""),
            tooltip=tooltip_cols,
        )
        .properties(height=height, title=title)
    )
    return chart


def quantile_thresholds(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"q25": 0.0, "q50": 0.0, "q75": 0.0, "q90": 0.0}
    return {
        "q25": float(np.quantile(values, 0.25)),
        "q50": float(np.quantile(values, 0.50)),
        "q75": float(np.quantile(values, 0.75)),
        "q90": float(np.quantile(values, 0.90)),
    }


def level_of_score(score: float, th: dict) -> str:
    if score >= th["q90"]:
        return "Çok yüksek"
    if score >= th["q75"]:
        return "Yüksek"
    if score >= th["q50"]:
        return "Orta"
    if score >= th["q25"]:
        return "Düşük"
    return "Çok düşük"


def add_level_column(df: pd.DataFrame, sim_col: str, th: dict, out_col: str = "level") -> pd.DataFrame:
    d = df.copy()
    d[out_col] = d[sim_col].apply(lambda s: level_of_score(float(s), th))
    return d


# -----------------------------
# LOADERS
# -----------------------------

@st.cache_data
def load_book_report(path: str = BOOK_REPORT_FILE):
    books = pd.read_excel(path, sheet_name="books")
    sim_matrix = pd.read_excel(path, sheet_name="similarity_matrix", index_col=0)
    top_pairs = pd.read_excel(path, sheet_name="top_pairs")
    per_book_topk = pd.read_excel(path, sheet_name="per_book_topk")

    # Types
    books["book_id"] = books["book_id"].astype(int)
    sim_matrix.index = sim_matrix.index.astype(int)
    sim_matrix.columns = sim_matrix.columns.astype(int)

    for c in ["book_id_1", "book_id_2"]:
        if c in top_pairs.columns:
            top_pairs[c] = top_pairs[c].astype(int)

    for c in ["book_id", "other_book_id"]:
        if c in per_book_topk.columns:
            per_book_topk[c] = per_book_topk[c].astype(int)

    # Ensure similarity numeric
    top_pairs["similarity"] = pd.to_numeric(top_pairs["similarity"], errors="coerce")
    per_book_topk["similarity"] = pd.to_numeric(per_book_topk["similarity"], errors="coerce")
    return books, sim_matrix, top_pairs, per_book_topk


@st.cache_data
def load_embeddings():
    df = None
    try:
        df = pd.read_pickle(EMBED_PKL)
    except FileNotFoundError:
        try:
            df = pd.read_excel(EMBED_XLSX)
            if "embedding" in df.columns and isinstance(df["embedding"].iloc[0], str):
                df["embedding"] = df["embedding"].apply(literal_eval)
        except FileNotFoundError:
            return None, None

    # Types
    for c in ["book_id", "chapter_id", "outcome_id"]:
        if c in df.columns:
            df[c] = df[c].astype(int)

    X = np.vstack(df["embedding"].to_numpy()).astype(np.float32, copy=False)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = X / np.clip(norms, 1e-12, None)
    return df, X_norm


@st.cache_data
def compute_book_vectors(df_emb: pd.DataFrame):
    grouped = (
        df_emb
        .groupby(["book_id", "book"])["embedding"]
        .apply(lambda rows: np.mean(np.vstack(rows.to_numpy()), axis=0))
        .reset_index()
    )
    B = np.vstack(grouped["embedding"].to_numpy()).astype(np.float32, copy=False)
    norms = np.linalg.norm(B, axis=1, keepdims=True)
    B_norm = B / np.clip(norms, 1e-12, None)
    return grouped, B_norm


def ensure_outcome_assets(df_emb: pd.DataFrame, X_norm: np.ndarray):
    """
    Lazily compute:
      - outcome similarity matrix S (n x n)
      - thresholds for all pairs and cross-book pairs
    Stored in st.session_state to avoid hashing overhead.
    """
    if df_emb is None or X_norm is None:
        return None, None

    if "outcome_sim" not in st.session_state:
        with st.spinner("Çıktı benzerlik matrisi hazırlanıyor (ilk seferde birkaç saniye sürebilir)..."):
            X = X_norm.astype(np.float32, copy=False)
            S = X @ X.T  # (n, n)
            np.fill_diagonal(S, -1.0)
            st.session_state["outcome_sim"] = S

    S = st.session_state["outcome_sim"]

    if "outcome_thresholds" not in st.session_state:
        with st.spinner("Çıktı eşik değerleri hesaplanıyor..."):
            n = S.shape[0]
            tri = np.triu_indices(n, k=1)
            vals_all = S[tri]

            book_ids = df_emb["book_id"].to_numpy()
            mask_cross = book_ids[tri[0]] != book_ids[tri[1]]
            vals_cross = vals_all[mask_cross]

            th_all = quantile_thresholds(vals_all)
            th_cross = quantile_thresholds(vals_cross) if vals_cross.size > 0 else th_all

            st.session_state["outcome_thresholds"] = {"all": th_all, "cross": th_cross}

    return S, st.session_state["outcome_thresholds"]


# -----------------------------
# OUTCOME MATCH HELPERS
# -----------------------------

def build_outcome_pair_rows(df_emb: pd.DataFrame, idx_a: np.ndarray, idx_b: np.ndarray, sims: np.ndarray, th: dict):
    rows = []
    for i, j, s in zip(idx_a.tolist(), idx_b.tolist(), sims.tolist()):
        ra = df_emb.iloc[int(i)]
        rb = df_emb.iloc[int(j)]
        rows.append({
            "similarity": float(s),
            "level": level_of_score(float(s), th),
            "book_1": ra["book"],
            "chapter_1": ra["chapter"],
            "outcome_id_1": int(ra["outcome_id"]),
            "outcome_1": ra["outcome"],
            "book_2": rb["book"],
            "chapter_2": rb["chapter"],
            "outcome_id_2": int(rb["outcome_id"]),
            "outcome_2": rb["outcome"],
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["similarity"] = out["similarity"].round(3)
    return out


def top_outcome_pairs(df_emb: pd.DataFrame, S: np.ndarray, thresholds: dict, top_n: int = 50, cross_book: bool = True, mode: str = "most", level_filter: list = None):
    """
    mode: "most" or "least"
    level_filter: list of levels to include e.g. ["Çok yüksek", "Orta"]. If None/empty, include all.
    """
    n = S.shape[0]
    tri = np.triu_indices(n, k=1)
    vals = S[tri].astype(np.float32, copy=False)
    ia, ib = tri

    if cross_book:
        book_ids = df_emb["book_id"].to_numpy()
        mask = book_ids[ia] != book_ids[ib]
        vals = vals[mask]
        ia = ia[mask]
        ib = ib[mask]
        th = thresholds["cross"]
    else:
        th = thresholds["all"]

    # Filter by level if requested
    if level_filter:
        # Build a mask for the requested levels
        # Levels: Çok yüksek (>=q90), Yüksek (>=q75, <q90), Orta (>=q50, <q75), Düşük (>=q25, <q50), Çok düşük (<q25)
        level_mask = np.zeros_like(vals, dtype=bool)
        
        # Helper to add to mask
        def add_range(low, high):
            # high is exclusive, low is inclusive inside logic, but for float comparisons we must be careful.
            # strict logic:
            # Cy: >= q90
            # Y:  >= q75 & < q90
            # O:  >= q50 & < q75
            # D:  >= q25 & < q50
            # Cd: < q25
            
            # Note: For the highest bin, we just need >= (handled usually)
            pass

        any_filter = False
        if "Çok yüksek" in level_filter:
            level_mask |= (vals >= th["q90"])
            any_filter = True
        
        if "Yüksek" in level_filter:
            # strict less than q90 to avoid duplicates if specific ranges matter, though overlapping boundaries usually go to higher
            level_mask |= (vals >= th["q75"]) & (vals < th["q90"])
            any_filter = True
            
        if "Orta" in level_filter:
            level_mask |= (vals >= th["q50"]) & (vals < th["q75"])
            any_filter = True
            
        if "Düşük" in level_filter:
            level_mask |= (vals >= th["q25"]) & (vals < th["q50"])
            any_filter = True
            
        if "Çok düşük" in level_filter:
            level_mask |= (vals < th["q25"])
            any_filter = True
            
        if any_filter:
            vals = vals[level_mask]
            ia = ia[level_mask]
            ib = ib[level_mask]

    if vals.size == 0:
        return pd.DataFrame(), th

    top_n = int(min(top_n, vals.size))
    
    if mode == "least":
        # partition smallest
        sel = np.argpartition(vals, top_n - 1)[:top_n]
        sel = sel[np.argsort(vals[sel])]  # ascending
    else:
        # partition largest
        sel = np.argpartition(-vals, top_n - 1)[:top_n]
        sel = sel[np.argsort(-vals[sel])]  # descending

    return build_outcome_pair_rows(df_emb, ia[sel], ib[sel], vals[sel], th), th


def ensure_best_cross_matches(df_emb: pd.DataFrame, S: np.ndarray, thresholds: dict):
    """
    For each outcome i, find the best match j where book differs.
    Cache as a DataFrame in session_state.
    """
    if "best_cross_matches" in st.session_state:
        return st.session_state["best_cross_matches"]

    book_ids = df_emb["book_id"].to_numpy()
    n = len(book_ids)
    th = thresholds["cross"]

    rows = []
    with st.spinner("Her çıktı için en iyi (farklı ders) eşleşme hesaplanıyor..."):
        for i in range(n):
            sims = S[i]
            mask = book_ids != book_ids[i]
            masked = np.where(mask, sims, -1.0)
            j = int(masked.argmax())
            s = float(masked[j])
            if j < 0 or s < 0:
                continue
            ri = df_emb.iloc[i]
            rj = df_emb.iloc[j]
            rows.append({
                "similarity": round(s, 3),
                "level": level_of_score(s, th),
                "book": ri["book"],
                "chapter": ri["chapter"],
                "outcome_id": int(ri["outcome_id"]),
                "outcome": ri["outcome"],
                "match_book": rj["book"],
                "match_chapter": rj["chapter"],
                "match_outcome_id": int(rj["outcome_id"]),
                "match_outcome": rj["outcome"],
            })

    dfm = pd.DataFrame(rows).sort_values("similarity", ascending=False).reset_index(drop=True)
    st.session_state["best_cross_matches"] = dfm
    return dfm


# -----------------------------
# PAGES
# -----------------------------

def page_overview(books: pd.DataFrame, top_pairs: pd.DataFrame):
    st.markdown("## 📌 Genel Bakış")
    st.write(
        "Bu panel, **öğrenme çıktıları** üzerinden derslerin/kitapların "
        "birbiriyle ne kadar örtüştüğünü ve programın genel yapısını görselleştirir."
    )

    n_books = int(books["book_id"].nunique())
    total_outcomes = int(books["n_outcomes"].sum())
    avg_outcomes = total_outcomes / n_books if n_books else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Toplam ders", n_books)
    c2.metric("Toplam öğrenme çıktısı", total_outcomes)
    c3.metric("Ders başına ortalama LÇ", f"{avg_outcomes:.1f}")

    st.markdown("### 📚 En yoğun 10 ders (öğrenme çıktısı sayısına göre)")
    top10 = books.sort_values("n_outcomes", ascending=False).head(10).copy()
    chart = bar_sorted(top10, y_col="book", x_col="n_outcomes", title="En yoğun 10 ders", ascending=False, height=320)
    st.altair_chart(chart, use_container_width=True)

    st.markdown("### 🔁 En çok benzer ilk 10 ders çifti")
    t10 = top_pairs.sort_values("similarity", ascending=False).head(10)
    st.dataframe(t10, use_container_width=True)


def page_book_similarities(books: pd.DataFrame, sim_matrix: pd.DataFrame, top_pairs: pd.DataFrame):
    st.markdown("## 🔁 Ders–Ders Benzerlikleri")

    left, right = st.columns([1, 1])
    with left:
        mode = st.radio("Liste modu:", ["En çok benzer", "En az benzer"], horizontal=True)
    with right:
        top_n = st.slider("Kaç çift gösterilsin?", 5, 100, 20, 5)

    if mode == "En çok benzer":
        min_sim = st.slider("Minimum benzerlik eşiği", 0.0, 1.0, 0.7, 0.05)
        df = top_pairs[top_pairs["similarity"] >= min_sim].sort_values("similarity", ascending=False).head(top_n)
        st.markdown("### 📄 En çok benzer ders çiftleri")
    else:
        df = top_pairs.sort_values("similarity", ascending=True).head(top_n)
        st.markdown("### 🧊 En az benzer ders çiftleri")

    st.dataframe(df, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🎯 Seçilen bir dersin diğerlerine göre benzerlik profili")

    book_name = st.selectbox("Ders seç:", books["book"].tolist())
    book_id = int(books.loc[books["book"] == book_name, "book_id"].iloc[0])

    if book_id not in sim_matrix.index:
        st.warning("Seçilen ders benzerlik matrisinde bulunamadı.")
        return

    sims = sim_matrix.loc[book_id].copy()
    sim_df = pd.DataFrame({"other_book_id": sims.index.astype(int), "similarity": sims.values})
    sim_df = sim_df[sim_df["other_book_id"] != book_id]
    sim_df = sim_df.merge(books[["book_id", "book"]].rename(columns={"book_id": "other_book_id"}), on="other_book_id", how="left")
    sim_df = sim_df.rename(columns={"book": "other_book"})
    sim_df["similarity"] = pd.to_numeric(sim_df["similarity"], errors="coerce")

    prof_mode = st.radio("Profil görünümü:", ["En çok benzer 10", "En az benzer 10"], horizontal=True)
    if prof_mode == "En çok benzer 10":
        prof = sim_df.sort_values("similarity", ascending=False).head(10)
        chart = bar_sorted(prof, y_col="other_book", x_col="similarity", title="En çok benzer 10 ders", ascending=False, height=360)
    else:
        prof = sim_df.sort_values("similarity", ascending=True).head(10)
        chart = bar_sorted(prof, y_col="other_book", x_col="similarity", title="En az benzer 10 ders", ascending=True, height=360)

    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(prof, use_container_width=True)
    with c2:
        st.altair_chart(chart, use_container_width=True)


def page_book_detail(books: pd.DataFrame, per_book_topk: pd.DataFrame, sim_matrix: pd.DataFrame):
    st.markdown("## 📖 Ders Detay Analizi")

    book_name = st.selectbox("Bir ders seçin:", books["book"].tolist())
    row = books.loc[books["book"] == book_name].iloc[0]
    book_id = int(row["book_id"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Ders ID", book_id)
    c2.metric("Bölüm sayısı", int(row["n_chapters"]))
    c3.metric("Öğrenme çıktısı sayısı", int(row["n_outcomes"]))

    st.markdown("### 🔍 Bu dersin en çok benzediği dersler (Top-K)")
    topk = per_book_topk[per_book_topk["book_id"] == book_id].copy()
    if topk.empty:
        st.info("per_book_topk sheet'inde bu ders için kayıt yok.")
    else:
        topk = topk.sort_values(["similarity", "rank"], ascending=[False, True])
        chart = bar_sorted(topk, y_col="other_book", x_col="similarity", title="En benzer dersler", ascending=False, height=320)
        c1, c2 = st.columns([2, 3])
        with c1:
            st.dataframe(topk[["rank", "other_book", "similarity"]], use_container_width=True)
        with c2:
            st.altair_chart(chart, use_container_width=True)

    st.markdown("### 🧊 Bu derse en az benzeyen dersler")
    if book_id not in sim_matrix.index:
        st.warning("Benzerlik matrisi içinde bu ders yok.")
        return

    sims = sim_matrix.loc[book_id]
    least = pd.DataFrame({"other_book_id": sims.index.astype(int), "similarity": sims.values})
    least = least[least["other_book_id"] != book_id]
    least = least.merge(books[["book_id", "book"]].rename(columns={"book_id": "other_book_id"}), on="other_book_id", how="left")
    least["similarity"] = pd.to_numeric(least["similarity"], errors="coerce")
    least = least.sort_values("similarity", ascending=True).head(10)
    least = least.rename(columns={"book": "other_book"})

    chart2 = bar_sorted(least, y_col="other_book", x_col="similarity", title="En az benzer 10 ders", ascending=True, height=320)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(least[["other_book", "similarity"]], use_container_width=True)
    with c2:
        st.altair_chart(chart2, use_container_width=True)


def page_clusters(books: pd.DataFrame, df_emb: pd.DataFrame):
    st.markdown("## 🌈 Kümeler & Harita")

    if df_emb is None:
        st.warning("Embedding dosyası bulunamadı. (AOF_Proje_With_Embeddings.pkl/.xlsx)")
        return
    if not HAS_SKLEARN:
        st.warning("Bu sayfa için scikit-learn gerekli: `pip3 install scikit-learn umap-learn`")
        return

    grouped, B_norm = compute_book_vectors(df_emb)
    merged = grouped.merge(books[["book_id", "n_chapters", "n_outcomes"]], on="book_id", how="left")

    st.write("Kümeler: benzer içerikli dersleri gruplar. Harita: derslerin yakınlığını 2 boyutta gösterir.")

    c1, c2, c3 = st.columns(3)
    with c1:
        k = st.slider("Küme sayısı (KMeans)", 3, 10, 5, 1)
    with c2:
        n_neighbors = st.slider("Harita komşuluk (UMAP n_neighbors)", 2, 20, 8, 1)
    with c3:
        min_dist = st.slider("Harita sıkılığı (UMAP min_dist)", 0.0, 0.9, 0.2, 0.05)

    km = KMeans(n_clusters=k, random_state=42)
    merged["cluster"] = km.fit_predict(B_norm).astype(int)

    if HAS_UMAP:
        reducer = umap.UMAP(n_neighbors=int(n_neighbors), min_dist=float(min_dist), metric="cosine", random_state=42)
        coords = reducer.fit_transform(B_norm)
        method = "UMAP"
    else:
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(B_norm)
        method = "PCA"

    merged["x"] = coords[:, 0]
    merged["y"] = coords[:, 1]

    st.markdown(f"### 📍 Ders haritası ({method})")

    show_labels = st.checkbox("Ders isimlerini noktaların üstünde göster (kalabalık olabilir)", value=False)

    base = alt.Chart(merged).encode(
        x=alt.X("x:Q", axis=alt.Axis(title="Boyut 1")),
        y=alt.Y("y:Q", axis=alt.Axis(title="Boyut 2")),
        color=alt.Color("cluster:N", title="Küme"),
        tooltip=["book", "n_outcomes", "n_chapters", "cluster"],
    )

    points = base.mark_circle(size=230, stroke="black", strokeWidth=0.7, opacity=0.88)
    chart = points
    if show_labels:
        labels = base.mark_text(align="left", dx=10, dy=-5, fontSize=11).encode(text="book:N")
        chart = points + labels

    st.altair_chart(chart.interactive(), use_container_width=True)

    st.markdown("### 🧩 Küme özeti")
    cs = (
        merged.groupby("cluster")
        .agg(n_books=("book_id", "nunique"), total_outcomes=("n_outcomes", "sum"))
        .reset_index()
        .sort_values("n_books", ascending=False)
    )
    cs["avg_outcomes_per_book"] = (cs["total_outcomes"] / cs["n_books"]).round(1)
    st.dataframe(cs, use_container_width=True)


def page_outcome_similarity(df_emb: pd.DataFrame, X_norm: np.ndarray):
    st.markdown("## 🎯 Çıktı Benzerliği (Outcome)")

    if df_emb is None or X_norm is None:
        st.warning("Embedding dosyası bulunamadı. Outcome benzerliği için embedding gerekir.")
        return

    S, ths = ensure_outcome_assets(df_emb, X_norm)

    c1, c2 = st.columns([1, 2])
    with c1:
        book = st.selectbox("Ders seç:", sorted(df_emb["book"].unique().tolist()))
    subset = df_emb[df_emb["book"] == book].copy().reset_index().rename(columns={"index": "orig_index"})
    subset["label"] = subset.apply(
        lambda r: f"[{int(r['orig_index'])}] Bölüm {int(r['chapter_id'])} / Çıktı {int(r['outcome_id'])}: "
                  f"{str(r['outcome'])[:80]}{'...' if len(str(r['outcome']))>80 else ''}",
        axis=1
    )
    with c2:
        choice = st.selectbox("Bir öğrenme çıktısı seç:", subset["label"].tolist())

    row_sel = subset[subset["label"] == choice].iloc[0]
    idx = int(row_sel["orig_index"])

    c3, c4, c5 = st.columns(3)
    with c3:
        top_n = st.slider("Kaç sonuç?", 5, 50, 15, 1)
    with c4:
        different_book = st.checkbox("Sadece farklı dersteki çıktılar", value=True)
    with c5:
        level_filter = st.multiselect("Seviye filtresi", LEVELS, default=["Çok yüksek", "Yüksek"])

    th = ths["cross"] if different_book else ths["all"]

    with st.expander("📌 Bu sayfadaki seviye eşikleri (Outcome)"):
        st.write({
            "Çok yüksek >= Q90": round(th["q90"], 3),
            "Yüksek >= Q75": round(th["q75"], 3),
            "Orta >= Q50": round(th["q50"], 3),
            "Düşük >= Q25": round(th["q25"], 3),
        })

    query_vec = X_norm[idx].astype(np.float32, copy=False)
    sims = (X_norm @ query_vec).astype(np.float32, copy=False)
    sims[idx] = -1.0

    if different_book:
        mask = (df_emb["book_id"].to_numpy() != int(df_emb.iloc[idx]["book_id"]))
        sims = np.where(mask, sims, -1.0)

    cand_k = max(top_n * 5, 100)
    cand_k = min(cand_k, sims.size)

    sel = np.argpartition(-sims, cand_k - 1)[:cand_k]
    sel = sel[np.argsort(-sims[sel])]

    res = df_emb.iloc[sel][["book", "chapter", "outcome_id", "outcome"]].copy()
    res["similarity"] = sims[sel]
    res["similarity"] = res["similarity"].round(3)
    res["level"] = res["similarity"].apply(lambda s: level_of_score(float(s), th))

    if level_filter:
        res = res[res["level"].isin(level_filter)]

    res = res.sort_values("similarity", ascending=False).head(top_n)

    st.markdown("### Seçilen öğrenme çıktısı")
    st.info(
        f"**Ders:** {df_emb.iloc[idx]['book']}\n\n"
        f"**Bölüm:** {df_emb.iloc[idx]['chapter']}\n\n"
        f"**Çıktı {int(df_emb.iloc[idx]['outcome_id'])}:** {df_emb.iloc[idx]['outcome']}"
    )

    st.markdown("### En benzer çıktılar (seviye filtresi uygulanmış)")
    st.dataframe(res, use_container_width=True)

    top10 = res.head(10).copy()
    if not top10.empty:
        top10["label"] = top10.apply(lambda r: f"{r['book']} | Ç{int(r['outcome_id'])}", axis=1)
        chart = bar_sorted(top10, y_col="label", x_col="similarity", title="En benzer ilk 10 çıktı", ascending=False, height=360)
        st.altair_chart(chart, use_container_width=True)


def page_outcome_matches(df_emb: pd.DataFrame, X_norm: np.ndarray):
    st.markdown("## 🔗 Dersler arası Çıktı Eşleşmeleri")

    if df_emb is None or X_norm is None:
        st.warning("Embedding dosyası yok. Bu sayfa için embedding gerekiyor.")
        return

    S, ths = ensure_outcome_assets(df_emb, X_norm)

    tabs = st.tabs(["🌟 En benzeşen çıktı çiftleri", "🎯 Her çıktı için en iyi eşleşme"])

    with tabs[0]:
        c1, c2, c3 = st.columns(3)
        with c1:
            top_n = st.slider("Kaç eşleşme gösterilsin?", 10, 300, 50, 10)
        with c2:
            cross_book = st.checkbox("Sadece farklı dersler", value=True)
        with c3:
            level_pick = st.multiselect("Seviye filtresi", LEVELS, default=["Çok yüksek", "Yüksek"], key="tab1_level_pick")

        mode = st.radio("Liste tipi:", ["En benzer", "En az benzer"], horizontal=True)
        pair_df, th = top_outcome_pairs(
            df_emb, S, ths,
            top_n=int(top_n),
            cross_book=bool(cross_book),
            mode=("least" if mode == "En az benzer" else "most"),
            level_filter=level_pick
        )

        if pair_df.empty:
            st.info("Gösterilecek eşleşme bulunamadı.")
        else:
            st.dataframe(pair_df, use_container_width=True)

            xbytes = to_excel_bytes({"outcome_pairs": pair_df})
            st.download_button(
                "⬇️ Excel olarak indir",
                data=xbytes,
                file_name="outcome_pairs.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

    with tabs[1]:
        st.write("Her öğrenme çıktısı için, **farklı dersteki** en iyi eşleşmeyi gösterir.")
        c1, c2, c3 = st.columns(3)
        with c1:
            book_filter = st.selectbox("Kaynak ders filtresi", ["(Hepsi)"] + sorted(df_emb["book"].unique().tolist()))
        with c2:
            level_pick = st.multiselect("Seviye filtresi", LEVELS, default=["Çok yüksek", "Yüksek"], key="tab2_level_pick")
        with c3:
            min_sim = st.slider("Minimum benzerlik (ek filtre)", 0.0, 1.0, 0.0, 0.05)

        best_df = ensure_best_cross_matches(df_emb, S, ths)

        df_show = best_df.copy()
        if book_filter != "(Hepsi)":
            df_show = df_show[df_show["book"] == book_filter]
        if level_pick:
            df_show = df_show[df_show["level"].isin(level_pick)]
        df_show = df_show[df_show["similarity"] >= float(min_sim)]
        df_show = df_show.sort_values("similarity", ascending=False)

        st.dataframe(df_show.head(200), use_container_width=True)

        xbytes = to_excel_bytes({"best_cross_matches": df_show})
        st.download_button(
            "⬇️ Excel olarak indir",
            data=xbytes,
            file_name="best_cross_matches.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def page_thresholds(top_pairs: pd.DataFrame, df_emb: pd.DataFrame, X_norm: np.ndarray):
    st.markdown("## 🎚 Eşik Analizi")
    tab1, tab2 = st.tabs(["📘 Ders (kitap) eşikleri", "🧩 Çıktı (outcome) eşikleri"])

    with tab1:
        sims = top_pairs["similarity"].dropna().to_numpy()
        th = quantile_thresholds(sims)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Min", f"{np.min(sims):.2f}")
        c2.metric("Ortalama", f"{np.mean(sims):.2f}")
        c3.metric("Medyan (Q50)", f"{th['q50']:.2f}")
        c4.metric("Q75", f"{th['q75']:.2f}")
        c5.metric("Q90", f"{th['q90']:.2f}")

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

        df_levels = add_level_column(top_pairs, "similarity", th, out_col="level")
        level_choice = st.selectbox("Belirli bir seviyeyi incele:", LEVELS)
        filt = df_levels[df_levels["level"] == level_choice].copy()
        filt = filt.sort_values("similarity", ascending=(level_choice in ["Düşük", "Çok düşük"]))
        st.dataframe(filt.head(50), use_container_width=True)

    with tab2:
        if df_emb is None or X_norm is None:
            st.warning("Embedding dosyası yok. Çıktı eşikleri için embedding gerekiyor.")
            return

        S, ths = ensure_outcome_assets(df_emb, X_norm)

        cross_only = st.checkbox("Eşik hesabını sadece farklı dersler üzerinden göster", value=True)
        th = ths["cross"] if cross_only else ths["all"]

        st.write({
            "Çok yüksek >= Q90": round(th["q90"], 3),
            "Yüksek >= Q75": round(th["q75"], 3),
            "Orta >= Q50": round(th["q50"], 3),
            "Düşük >= Q25": round(th["q25"], 3),
        })

        n = S.shape[0]
        tri = np.triu_indices(n, k=1)
        vals_all = S[tri].astype(np.float32, copy=False)

        if cross_only:
            book_ids = df_emb["book_id"].to_numpy()
            mask = book_ids[tri[0]] != book_ids[tri[1]]
            vals = vals_all[mask]
        else:
            vals = vals_all

        if vals.size > 200000:
            rng = np.random.default_rng(42)
            vals = rng.choice(vals, size=200000, replace=False)

        hist_df = pd.DataFrame({"similarity": vals})
        hist = (
            alt.Chart(hist_df)
            .mark_bar()
            .encode(
                x=alt.X("similarity:Q", bin=alt.Bin(step=0.05), title="Benzerlik"),
                y=alt.Y("count()", title="Çıktı çifti sayısı"),
            )
            .properties(height=300)
        )
        st.altair_chart(hist, use_container_width=True)

        st.markdown("### 🔍 Seviye bazında örnek çıktı çiftleri")
        level_choice = st.selectbox("Seviye seç:", LEVELS, key="out_level_choice")
        pair_df, _ = top_outcome_pairs(
            df_emb, S, ths, 
            top_n=50, 
            cross_book=cross_only, 
            mode="most", 
            level_filter=[level_choice]
        )
        st.dataframe(pair_df, use_container_width=True)


def page_about():
    st.markdown("## ℹ️ Panel Hakkında")
    st.write(
        """
Bu panel 3 seviyede karar destek üretir:

1) **Ders (kitap) seviyesi**
- Hangi dersler çok örtüşüyor? (tekrar / konsolidasyon fırsatı)
- Hangi dersler daha özgün? (programın ayırt edici tarafı)

2) **Küme (tema) seviyesi**
- Dersler hangi tematik gruplara ayrılıyor?
- Programın ağırlık merkezleri nerede?

3) **Öğrenme çıktısı (outcome) seviyesi**
- Bir çıktının başka derslerdeki en yakın karşılığı nedir?
- En benzeşen çıktı çiftleri hangileri? (mikro düzey tekrar / uyum)
- Seviye eşikleri (Çok yüksek / Yüksek / Orta / Düşük) veriye göre otomatik çıkar.

Not: Eşikler **quantile (yüzdelik)** tabanlıdır; yani “0.75 yüksek mi?” sorusuna,
verinin dağılımına göre cevap verir.
        """
    )


# -----------------------------
# MAIN
# -----------------------------

def main():
    st.title("📚 Müfredat Benzerlik Paneli")
    st.caption("Öğrenme çıktıları üzerinden dersler arası benzerlik, kümelenme ve çıktı eşleşme analizi.")

    try:
        books, sim_matrix, top_pairs, per_book_topk = load_book_report()
    except Exception as e:
        st.error(f"`{BOOK_REPORT_FILE}` okunamadı: {e}")
        st.stop()

    df_emb, X_norm = load_embeddings()

    with st.sidebar:
        st.header("🔎 Navigasyon")
        page = st.radio(
            "Sayfa seç:",
            [
                "Genel Bakış",
                "Ders Benzerlikleri",
                "Ders Detay",
                "Kümeler & Harita",
                "Çıktı Benzerliği",
                "Çıktı Eşleşmeleri",
                "Eşik Analizi",
                "Hakkında",
            ],
        )
        st.markdown("---")
        st.caption("Dosyalar aynı klasörde olmalı:")
        st.code(f"{BOOK_REPORT_FILE}\n{EMBED_PKL}  (veya {EMBED_XLSX})", language="text")

    if page == "Genel Bakış":
        page_overview(books, top_pairs)
    elif page == "Ders Benzerlikleri":
        page_book_similarities(books, sim_matrix, top_pairs)
    elif page == "Ders Detay":
        page_book_detail(books, per_book_topk, sim_matrix)
    elif page == "Kümeler & Harita":
        page_clusters(books, df_emb)
    elif page == "Çıktı Benzerliği":
        page_outcome_similarity(df_emb, X_norm)
    elif page == "Çıktı Eşleşmeleri":
        page_outcome_matches(df_emb, X_norm)
    elif page == "Eşik Analizi":
        page_thresholds(top_pairs, df_emb, X_norm)
    else:
        page_about()


if __name__ == "__main__":
    main()
