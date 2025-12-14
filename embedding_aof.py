import pandas as pd
from openai import OpenAI
from tqdm import tqdm  # ilerleme çubuğu için, istersen kullanma

# 1. OpenAI client
client = OpenAI(api_key="")  # <-- DEĞİŞTİR

# 2. Excel'i oku
df = pd.read_excel("AOF_Proje_Cleaned.xlsx")  # dosya adını kendi dosyana göre değiştir

# 3. Embedding alacağımız metinler (temiz outcome sütunu)
texts = df["outcome"].astype(str).tolist()

embeddings = []
batch_size = 100  # 1025 satır için gayet ideal

for i in tqdm(range(0, len(texts), batch_size)):
    batch = texts[i:i+batch_size]

    response = client.embeddings.create(
        model="text-embedding-3-large",
        input=batch
    )

    batch_embeddings = [item.embedding for item in response.data]
    embeddings.extend(batch_embeddings)

# Güvenlik: uzunluklar eşleşiyor mu?
assert len(embeddings) == len(df), "Satır sayısı ile embedding sayısı tutmuyor!"

# 4. DataFrame'e ekle
df["embedding"] = embeddings

# 5. Kaydetme seçenekleri

# a) Excel'e gömmek (liste string olarak gider ama iş görür)
df.to_excel("AOF_Proje_With_Embeddings.xlsx", index=False)

# b) Daha profesyonel yöntem: pickle / parquet
df.to_pickle("AOF_Proje_With_Embeddings.pkl")
# df.to_parquet("AOF_Proje_With_Embeddings.parquet")
