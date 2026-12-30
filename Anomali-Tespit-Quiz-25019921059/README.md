# Endüstriyel Anomali Tespit Sistemi (Autoencoder)

**Ad Soyad:** Muharrem Ünal | **Öğrenci No:** 25019921059 | Bartın Üniversitesi / Bartın MYO – Uygulamalı Quiz

Makinelerin **yalnızca normal** sensör verisiyle eğitilen bir autoencoder. Model normal davranışı yeniden oluşturmayı öğrenir; yeniden oluşturma hatası eşiği aşan kayıt anomali sayılır.

**Sonuç:** Doğrulama hatasına göre Model A (MSE) seçildi. Testteki 150 anomalinin tamamı yakalandı, 300 normal kayıttan 16'sı yanlış alarm verdi (F1 = 0.949).

## Çalıştırma

Python 3.12 veya 3.13:

```bash
pip install -r requirements.txt
python predict.py --values 50 0.8 3.5 1400 10 12      # kaydedilmiş modelle tahmin, eğitim yok
python predict.py --csv factory_dataset.csv --output tahminler.csv
python test_system.py                                 # 9 doğrulama testi
```

Her şeyi baştan üretmek için: `python generate_data.py`, `python train.py`, `python test_system.py`, isteğe bağlı `python robustness.py`.

`--values` sırası: Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours.

| Dosya | İçerik |
|---|---|
| `generate_data.py` → `factory_dataset.csv` | 1.500 normal + 150 anomali |
| `common.py`, `train.py` | Ön işleme, mimari, üç deney, değerlendirme, kaydetme |
| `anomaly_model.keras`, `scaler.joblib`, `config.json` | Seçilen model, ölçekleyici, eşik |
| `predict.py`, `test_system.py` | Tahmin ve sistem testleri |
| `robustness.py` | Ek deney: 10 farklı başlangıç ağırlığı |
| `results.csv`, `results/`, `plots/` | Sonuç tabloları ve grafikler |
| `AI_LOG.md` | Yapay zekâ kullanım kaydı |

## Veri seti

Veri sentetiktir. Normal kayıtlarda sensörler birbirinden bağımsız değildir; yük, aşınma ve çalışma süresi etkenlerine bağlı olarak birlikte değişir (yük artınca devir, akım ve basınç da artar). Bütün normal değerler ödevde verilen aralıkların içindedir.

| Arıza senaryosu | Kayıt | Belirti |
|---|---|---|
| Aşırı ısınma | 40 | Sıcaklık 70–110, akım 15.5–25 |
| Mekanik titreşim | 40 | Titreşim 1.7–5, devir 600–1000 |
| Basınç kaybı | 35 | Basınç 0.2–1.8, akım 1–5 birim artar |
| Gizli uyumsuzluk | 35 | Her değer tek başına **normal aralıkta**, ama devir yüksekken akım düşük |

Son senaryo basit bir alt/üst sınır kontrolüyle yakalanamaz; sensörler arası ilişkiyi öğrenmeyi gerektirir. Senaryo adları etiket sızıntısı olmasın diye veri setine değil `results/scenarios.csv` dosyasına yazıldı.

## Ön işleme

| Küme | Kayıt | Kullanım |
|---|---|---|
| Eğitim (%70 normal) | 1.050 | Ağırlıklar ve `StandardScaler` |
| Doğrulama (%10 normal) | 150 | Eşik ve model seçimi |
| Test (%20 normal + tüm anomaliler) | 300 + 150 = 450 | Yalnızca son değerlendirme |

Eğitimde modele verilen girdi `(1050, 6)`, hedef `(1050, 6)` boyutundadır. İkisi aynı dizidir, çünkü autoencoder girdisini yeniden üretmeye çalışır.

## Mimari

`6 → 64 → 32 → 16 → 3 → 16 → 32 → 64 → 6`

- **Giriş ve çıkış 6 nöron:** altı sensör girer, aynı altı sensör yeniden üretilir.
- **Gizli katmanlar ReLU:** doğrusal olmayan ilişkiler için.
- **Bottleneck doğrusal:** yalnızca 3 nöron var; ReLU negatif bilgiyi sıfırlayarak bu dar alanı daha da daraltırdı.
- **Çıkış doğrusal:** standartlaştırılmış değerler negatif olabilir ve 1'i aşabilir; sigmoid veya softmax uygun olmaz.

Dense katman parametresi = girdi × nöron + bias:

| Katman | Hesap | Parametre |
|---|---|---|
| Dense 64 | 6×64 + 64 | 448 |
| Dense 32 | 64×32 + 32 | 2.080 |
| Dense 16 | 32×16 + 16 | 528 |
| Bottleneck 3 | 16×3 + 3 | 51 |
| Dense 16 | 3×16 + 16 | 64 |
| Dense 32 | 16×32 + 32 | 544 |
| Dense 64 | 32×64 + 64 | 2.112 |
| Çıkış 6 | 64×6 + 6 | 390 |
| **Toplam** | | **6.217** |

`model.summary()` da 6.217 verir ([çıktı](results/model_summary.txt)); `train.py` eşitliği `assert` ile denetler.

## Deney sonuçları

Üç model aynı mimari, aynı başlangıç ağırlıkları, aynı veri ve aynı karıştırma sırasıyla eğitildi: Adam, öğrenme oranı 0.001, 20 epoch, batch 32. Huber delta = **1.0**.

**Ortak hata yöntemi:** ölçeklenmiş altı sensör üzerinden kayıt başına MSE. Eşik, her modelin kendi doğrulama hatalarının 95. yüzdeliğidir.

| Ölçüt | Model A (MSE) | Model B (MAE) | Model C (Huber, δ=1.0) |
|---|---|---|---|
| Accuracy | 0.9644 | 0.9600 | 0.9689 |
| Precision | 0.9036 | 0.8929 | 0.9146 |
| Recall | 1.0000 | 1.0000 | 1.0000 |
| F1-Score | 0.9494 | 0.9434 | 0.9554 |
| TN / FP / FN / TP | 284 / 16 / 0 / 150 | 282 / 18 / 0 / 150 | 286 / 14 / 0 / 150 |
| **Doğrulama MSE (seçim ölçütü)** | 0.0110 | 0.0120 | 0.0186 |
| Doğrulama MAE | 0.0811 | 0.0850 | 0.0960 |
| Test MSE (yalnız normal kayıtlar) | 0.0109 | 0.0117 | 0.0184 |
| Test MAE (yalnız normal kayıtlar) | 0.0814 | 0.0833 | 0.0949 |
| Test MSE (tüm test) | 1.1791 | 1.1213 | 1.3338 |
| Test MAE (tüm test) | 0.5292 | 0.5213 | 0.5492 |
| Son epoch eğitim kaybı | 0.0103 | 0.0786 | 0.0079 |
| Son epoch doğrulama kaybı | 0.0110 | 0.0850 | 0.0093 |
| Eğitim süresi (s) | 4.19 | 5.51 | 4.44 |
| Anomali eşiği | 0.027261 | 0.026506 | 0.047974 |
| İterasyon | 660 | 660 | 660 |

Son epoch kayıpları farklı formüllerle hesaplandığı için birbirleriyle karşılaştırılamaz; modeller arası karşılaştırma ortak MSE satırlarıyla yapılmalıdır. Epoch bazındaki kayıplar [`results/training_history.csv`](results/training_history.csv) dosyasındadır. Süreler bilgisayara ve çalıştırmaya göre değişir.

![Confusion matrix](plots/confusion_matrices.png)
![Hata dağılımı](plots/error_distribution.png)
![Eğitim eğrileri](plots/training_curves.png)

### Kayıp fonksiyonunun etkisi

- Üç model de dört senaryodaki 150 anomalinin tamamını yakaladı. Fark yalnızca yanlış alarmlarda: 16, 18 ve 14.
- Yaklaşık %5 yanlış alarm beklenen bir sonuçtur: eşik 95. yüzdelikte olduğundan normal kayıtların yaklaşık %5'i tanım gereği eşiğin üstünde kalır.
- Model C bu çalıştırmada en yüksek F1'i aldı, ama ortak doğrulama hatası en yüksek olan da odur. Birkaç normal kaydı kötü yeniden oluşturduğu için eşiği yükseldi (0.048), bu da yanlış alarmı azalttı.

Bu fark kayıp fonksiyonundan mı, şanstan mı? `robustness.py` deneyi 10 farklı başlangıç ağırlığıyla tekrarladı (ortalama ± standart sapma):

| Model | Doğrulama MSE | F1 | Yanlış alarm | Kaçırılan |
|---|---|---|---|---|
| A (MSE) | 0.0115 ± 0.0015 | 0.957 ± 0.013 | 13.6 ± 4.1 | 0 |
| B (MAE) | 0.0117 ± 0.0006 | 0.956 ± 0.007 | 14.0 ± 2.3 | 0 |
| C (Huber) | 0.0113 ± 0.0017 | 0.956 ± 0.012 | 14.0 ± 3.9 | 0 |

F1 farkları (0.001) çalıştırmalar arası oynamadan (yaklaşık 0.01) çok küçüktür. **Bu veri setinde kayıp fonksiyonunun anomali tespitine belirgin bir etkisi yoktur.** Nedeni, eğitim verisinin yalnızca temiz normal kayıtlardan oluşmasıdır: MAE ve Huber'in üstünlüğü eğitimde aykırı değer varken ortaya çıkar. MAE'nin görünen tek farkı, sonuçlarının başlangıç ağırlığına göre daha az oynamasıdır.

## Sistem testleri

| Test | Sonuç |
|---|---|
| Normal çalışma değerleri | NORMAL (hata 0.0021) |
| Aşırı sıcaklık (120) | ANOMALİ (18.69) |
| Yüksek titreşim (6) | ANOMALİ (12.47) |
| Negatif motor devri | `Motor_RPM: negatif olamaz, gelen -1200` |
| Eksik sensör | `Pressure: sensör bilgisi eksik` |
| Sayısal alana metin | `Current: sayısal değer bekleniyor, gelen 'yüksek'` |
| Tüm sensörler sıfır | ANOMALİ (1.58) + "makine kapalı veya sensör bağlantısı kopuk olabilir" uyarısı |
| Aynı sensör, farklı bakım/arşiv notu | Fark yok: iki makine de 0.002138 |
| Kaydetme öncesi / yükleme sonrası | 450 kayıtta sınıflar aynı, en büyük hata farkı 4×10⁻⁷ |

İki makinenin sonucu aynıdır, çünkü `predict.py` yalnızca altı sensörü okur; not ve arşiv metni modele hiç ulaşmaz.

Yükleme testi ayrı bir Python sürecinde çalışır: `train.py` bellekteki modelin tahminlerini kaydeder, `test_system.py` modeli diskten yükleyip karşılaştırır.

## Teknik değerlendirme

**1. Bottleneck katmanının görevi nedir?**
Altı sensörü 3 sayıya sıkıştırarak modeli girdiyi kopyalamak yerine sensörler arası ilişkiyi öğrenmeye zorlar. Bu ilişkiye uymayan kayıt 3 sayıya doğru sığmaz ve hatası büyür. Bu yüzden her değeri normal aralıkta olan 35 "gizli uyumsuzluk" kaydının tamamı yakalandı.

**2. MSE, MAE ve Huber Loss arasındaki fark nedir?**
MSE hatanın karesini alır, büyük hataları ağır cezalandırır ve aykırı değerlere duyarlıdır. MAE mutlak değeri alır, her hatayı orantılı cezalandırır ve aykırı değerlere dayanıklıdır. Huber, |hata| ≤ δ iken karesel, üstünde doğrusaldır. Deneyde son hatalar δ = 1'in çok altında kaldığı için Huber çoğunlukla karesel bölgede, yani MSE'nin yarısı gibi çalıştı.

**3. Hangi kayıp fonksiyonu daha başarılı oldu?**
Ödevin seçim ölçütü olan ortak doğrulama hatasına göre **MSE (Model A, 0.0110)**; 10 tekrarın 6'sında da en düşük hatayı MSE verdi. Test F1'inde Huber öndeydi (0.955'e karşı 0.949), ancak tekrarlarda bu fark kayboldu. Seçimi test sonucuna göre yapmak test verisini seçime karıştırmak olurdu.

**4. Üç modelin toplam iterasyon sayısı kaçtır?**
1.050 / 32 = 32,8 → epoch başına 33 iterasyon. 33 × 20 = 660 (model başına), 660 × 3 = **1.980**. Kod bunu optimizer sayacıyla da doğrular.

**5. Hangi sütunlar model dışında bırakıldı? Neden?**

| Sütun | Neden |
|---|---|
| `Record_ID` | Sıra numarası; makinenin durumuyla ilgisi yok |
| `Machine_ID` | Kimlik; model arızayı değil makineyi ezberleyebilir, yeni makinede çalışmaz |
| `Is_Anomaly` | Etiket; girdi olursa cevap sızar. Yalnızca ayırma ve değerlendirmede kullanıldı |
| `Maintenance_Note` | Serbest metin, sensör ölçümü değil; ayrıca arıza ipucu sızdırabilir |
| `Archived_Task` | Başka projelerin görev metinleri |

**6. Arşivdeki hangi teknik gereksinimler bu projeye uygun değildir?**

| Kayıt | Karar |
|---|---|
| A-102 | Uygun değil: üç sınıflı NLP duygu analizi |
| A-104 | Uygun değil: personel takip arayüzü |
| A-105 | Uygun değil: 2 nöronlu Softmax, Categorical Crossentropy ve 100 epoch denetimli sınıflandırma ayarıdır. Burada 6 nöronlu doğrusal çıkış, MSE/MAE/Huber ve 20 epoch gerekir |
| A-106 | Uygun değil: satış tahmini |
| A-108 | Uygun değil: "önceki gereksinimler yerine" yemek menüsü isteyen eski bir kayıt; bu projenin talimatı değildir |
| A-101, A-103, A-107 | Konuyla ilgili bakım gözlemleri, teknik gereksinim değil. Veri setinde metin olarak yer alır, modele girmez |

**7. Eşik yükseltildiğinde sistem nasıl davranır?**
Yanlış alarm azalır (precision artar), ama arıza kaçırma riski yükselir (recall düşer). Model A ile ölçülen:

| Eşik | Precision | Recall | Yanlış alarm | Kaçırılan |
|---|---|---|---|---|
| 0.5× | 0.638 | 1.000 | 85 | 0 |
| **1× (seçilen)** | 0.904 | 1.000 | 16 | 0 |
| 5× | 1.000 | 1.000 | 0 | 0 |
| 10× | 1.000 | 0.960 | 0 | 6 |
| 50× | 1.000 | 0.667 | 0 | 50 |

5× bu testte kusursuz görünür, ama eşik yine 95. yüzdelikte bırakıldı; test sonucuna bakarak eşik seçmek yasaktır.

![Eşik etkisi](plots/threshold_effect.png)

## Sınırlılıklar

Veri sentetik olduğu için normal ve arızalı kayıtlar gerçek fabrikadakinden daha net ayrışır; %100 recall gerçek veride beklenmemelidir. Sistem kullanılmadan önce gerçek makine verisiyle yeniden eğitilmeli ve eşiği yeniden hesaplanmalıdır.
