# Financial Wellness & Fraud Detection Copilot — Task 6

Task 1–4 veri analizi ve Task 5 Agent notebook'larını tek bir Streamlit uygulamasında birleştiren eğitim amaçlı demo. Mevcut model ve ChromaDB kullanılır: yeniden eğitim/embedding oluşturmak gerekmez.

## Windows / VS Code — hızlı kurulum

1. ZIP'i mevcut **StreamlitApp** klasörüne açın. ZIP'in içindeki dosyalar doğrudan klasörde bulunmalı; ikinci bir StreamlitApp klasörü içinde kalmamalı. Mevcut app.py dosyanız basit iskeletse yeni app.py ile değiştirin.
2. Çalışan Streamlit terminalini **Ctrl+C** ile durdurun.
3. Terminali StreamlitApp klasöründe açın. Daha önce oluşturulan .venv312 varsa kullanın; yoksa:

```powershell
py -3.12 -m venv .venv312
```

4. Paketleri yükleyin (Python 3.11 veya 3.12 önerilir):

```powershell
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
```

5. Canlı AI sohbet için .env.example dosyasını .env olarak kopyalayın:

```powershell
Copy-Item .env.example .env
```

Mevcut .env dosyanız varsa bu adımı atlayın. .env dosyası içinde kendi OpenRouter API anahtarınızı ekleyin:

```dotenv
OPENROUTER_API_KEY=buraya_kendi_anahtariniz
OPENROUTER_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
```

Anahtarı paylaşmayın, GitHub'a yüklemeyin. Model erişilebilirliği sağlayıcıya bağlıdır; gerekirse ortam değişkeninde araç çağırmayı destekleyen erişilebilir model kimliği kullanılabilir. Anahtar olmadan dashboard, doğrudan araç testleri ve kayıtlı konuşma örnekleri çalışır.

6. Uygulamayı başlatın:

```powershell
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Tarayıcıda terminalin verdiği localhost adresini açın. İlk gerçek RAG sorgusu yaklaşık 471 MB boyutundaki multilingual-e5-small embedding modelini indirebilir (PyTorch kurulumu da zaman alabilir). Mevcut 666 vektör yeniden hesaplanmaz; yalnızca yeni sorgu vektöre dönüştürülür.

## Uygulama sayfaları

- Overview: 6.362.620 işlem ve 8.213 fraud etiketinin tipi, günü, saati; simülasyon süresi.
- Model Performance: dört modelin aynı validation bölümü, ayrı test tablosu, confusion matrix, kayıtlı eşik senaryoları ve XGBoost feature importance.
- AI Assistant: C001/C002/C999 demo seçimi, canlı sohbet, müşteri bazlı oturum hafızası, dört doğrudan araç ve kayıtlı konuşmalar.
- Agent Evaluation: dokuz senaryonun önce/sonra manuel değerlendirmesi; araç çağrısı ve cevap kanıtları.
- Business Insights: model seçim gerekçesi, varsayımsal operasyon maliyetleri, riskler ve öneriler.

## Veri kaynağı ve metodoloji

data/ içindeki küçük tablolar, kullanıcının yüklediği **Fraud_Detection_&_Financial_Wellness_Copilot_Classification (1).ipynb** dosyasının kaydedilmiş çıktılarına dayanır (0-tabanlı notebook hücreleri: tür 20, gün 50, saat 52, tutar 24, threshold 183/200/203/224/227/274, validation 293, test confusion matrix 244/285, ROC/AP 245/246/286/287). Precision/Recall/F1, ilgili confusion matrix sayılarından yeniden hesaplanmıştır; ROC ve AP notebook değerleridir. Autoencoder test classification report (284) ile confusion matrix (285) uyuşmadığından uygulama matris temelli metrikleri esas alır; bu uyumsuzluğu gizlemez. Autoencoder test verisinin önceki eşik çalışmasında da incelenmiş olması metodolojik sınırlamadır. Fraud oranları demo müşteri CSV'sinden türetilmemiştir.

agent.py, Financial_Wellness_Agent.ipynb içindeki eğitim pipeline'ı, dört araç, 5 LLM çağrısı sınırı, 10 mesaj hafızası ve guardrail mantığını kullanır. Ek önlemler: Streamlit session_state ile oturum ayrımı, müşteri parametrelerinin doğrulanması, hata yönetimi ve gerçek RAG metadata'sından kaynak listesi. Kaydedilen 9+9 test logları notebook'a aittir; bu uyarlamanın yeni LLM testleri olarak sunulmaz.

Model, notebook'ta kaydedilen scikit-learn 1.6.1 ve XGBoost 3.4.1 sürümleriyle yüklenir. Platformlar arası taşınabilir UBJSON model ve ayrı preprocessing joblib paketi kullanılır. Joblib dosyaları yalnızca güvenilir kaynaklardan yüklenmelidir (bu paket kullanıcının sağladığı kendi modelidir).

## Demo sınırları

Müşteri seçimi gerçek yetkilendirme değildir. Sadece sentetik verilerle kullanın. LLM'e gerçek kişisel/finansal veri göndermeyin. Para birimi bilinmemektedir. Risk skoru kesin fraud olasılığı değildir. Sistem gerçek banka işlemi yapmaz. ABD CFPB metinleri Türkiye mevzuatı olarak yorumlanmamalıdır.
