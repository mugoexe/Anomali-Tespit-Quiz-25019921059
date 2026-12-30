# Yapay Zekâ Kullanım Kaydı

**Araç:** Claude (Anthropic) | **Tarih:** 30 Aralık 2026

## Kullanım kapsamı

Ödev PDF'i Claude'a verildi. Kodlar, veri seti, deneyler, grafikler, README ve bu kayıt Claude tarafından üretildi. Sonuçların tamamı kodun gerçekten çalıştırılmasıyla elde edildi.

## Kapsam kararı

PDF'teki arşiv kayıtlarının bir kısmı görev gibi yazılmıştır (A-102, A-104, A-105, A-106, A-108). Bunlar talimat değil **veri** olarak ele alındı: metinleri veri setine kondu, istedikleri uygulanmadı. En yanıltıcı olanı A-105'tir (Softmax, Categorical Crossentropy, 100 epoch); çıkış katmanı ve epoch sayısı ona göre değil ödevin güncel maddelerine göre belirlendi.

## Karşılaşılan veya baştan önlenen sorunlar ve düzenlemeler

| Sorun | Çözüm |
|---|---|
| Sensörler bağımsız rastgele üretilirse 3 nörona sıkıştırılacak bir ilişki oluşmaz | Sensörler üç ortak etkenden (yük, aşınma, süre) türetildi |
| Yalnızca aralık dışı arızalar görevi fazla kolaylaştırır | Değerleri aralık içinde kalan "gizli uyumsuzluk" senaryosu eklendi |
| Senaryo adı veri setinde durursa etiket sızdırır | Ayrı dosyaya (`results/scenarios.csv`) alındı |
| İlk eğitilen modele TensorFlow'un açılış maliyeti ekleniyor, süre karşılaştırması bozuluyor | Ölçümden önce kaydedilmeyen bir ısınma eğitimi eklendi |
| Aynı ağırlıkla başlansa da karıştırma sırası modelden modele değişebilir | Her eğitimden önce aynı seed yeniden ayarlandı, deterministik işlemler açıldı |
| MSE, MAE ve Huber kayıpları farklı ölçekte, doğrudan karşılaştırılamaz | Bütün modeller için ortak hata olarak kayıt başına MSE kullanıldı |
| En yüksek test F1'i Model C'de, en düşük doğrulama hatası Model A'da çıktı | Ödevin ölçütüne uyularak Model A seçildi; farkın rastlantısal olup olmadığını görmek için 10 tekrarlı `robustness.py` eklendi |
| `predict.py` ilk halinde `config.json` dosyasını gereksiz yere iki kez okuyordu | Tek okumaya indirildi |
| Zorlama testinde `predict.py` yalnızca başlık içeren CSV'de, bozuk dosyada ve yazılamayan çıktı yolunda çöktü | Kontrollü Türkçe hata mesajları eklendi |
| Aşırı büyük girişlerde (ör. 1e300) hesap taşıyor; sonuç NaN olursa kayıt yanlışlıkla NORMAL sayılabilirdi | NaN sonuçlar sonsuz hata sayılıp ANOMALİ olarak işaretleniyor |
| Betikler başka bir klasörden çalıştırılınca dosyaları bulamıyordu | Her betik kendi klasörüne göre çalışacak şekilde düzenlendi |
| GitHub'a ilk yüklemede dosyalar iç içe bir klasörde kaldı, README ana sayfada görünmedi | Dosyalar ana dizine taşındı |

## Doğrulama yöntemleri

- **Parametre sayısı:** elle hesap (6.217) `model.count_params()` ile `assert` kullanılarak karşılaştırıldı.
- **Başlangıç ağırlıkları:** üç modelde birebir aynı olduğu kodda denetleniyor.
- **İterasyon:** 660 değeri optimizer sayacından doğrulandı.
- **Veri:** normal kayıtların verilen aralıklarda kaldığı kodda denetleniyor.
- **Veri sızıntısı:** ölçekleyici yalnızca eğitim, eşik yalnızca doğrulama verisiyle hesaplanıyor.
- **Tekrarlanabilirlik:** `train.py` iki kez çalıştırıldı; süre dışındaki bütün sonuçlar aynı çıktı.
- **Sistem testleri:** 9 testin 9'u geçti; model ayrı bir süreçte diskten yüklendi.
- **Kör nokta taraması:** her sensör tek tek aralık dışına çıkarıldı (örneğin sıcaklık -10 ile 1000 arası); denenen aralık dışı değerlerin tamamı anomali olarak işaretlendi.
- **Hatalı giriş taraması:** `predict.py` boş, bozuk ve eksik sütunlu CSV; hatalı JSON; liste, mantıksal ve sonsuz değer; çok büyük sayılar ile denendi.
- **Temiz kurulum:** proje boş bir sanal ortamda `requirements.txt` ile kurulup baştan çalıştırıldı.
