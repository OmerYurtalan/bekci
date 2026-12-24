# Bekçi

[![CI](https://github.com/OmerYurtalan/bekci/actions/workflows/ci.yml/badge.svg)](https://github.com/OmerYurtalan/bekci/actions/workflows/ci.yml)

**Sorun görünce görevliyi çağıran güvenlik kamerası asistanı.** Elinde bıçak, sopa ya da makas olan birini, kavgayı ve yoğun kalabalığı fark eder, sesli uyarır ve olayı yakınlaştırılmış fotoğrafıyla görevlinin önüne getirir.

![Kişi takibi](docs/takip.gif)

## Neden yaptım?

Güvenlik kameralarını izleyen görevli saatlerce, çoğunda hiçbir şey olmayan ekranlara bakıyor. İnsan dikkati buna uzun süre dayanmaz ve asıl olay gözden kaçabilir. Bekçi bu işi tersine çeviriyor: görevli ekranı değil, **program ekranı izliyor** ve yalnızca bakmaya değer bir şey olunca görevliyi çağırıyor.

Son kararı her zaman insan verir. Bekçi kimseyi tanımaz, suçlu ilan etmez, yalnızca "buraya bir bak" der.

## Ne yapar?

| Olay | Nasıl anlar? | Ne zaman alarm verir? |
|---|---|---|
| Tehlikeli nesne | YOLO nesneyi bulur, nesne en yakın kişiye bağlanır | Son 15 karenin en az 6'sında görülürse |
| Kavga, itiş kakış | Yakın duran kişilerin kol, bacak ve gövde hareketi ölçülür | Yaklaşık 2 saniye sürerse |
| Yoğun kalabalık | Birbirine yakın kişiler gruplanır | 8 kişi 5 saniye bir arada kalırsa |

Alarmda ses çalar, olayın yakın görüntüsü ekranın köşesinde çıkar ve olay sayfasına eklenir:

![Olay ekranı](docs/olay-ekrani.png)

## Kurulum ve kullanım

Python 3.10 veya üstü gerekir.

```bash
pip install -e ".[yolo]"

bekci                                    # bilgisayar kamerası
bekci video.mp4 -o sonuc.mp4             # video dosyası
bekci --kavga-esik 0.6 --kalabalik 12    # ayarları değiştir
BEKCI_KAYNAK="rtsp://kullanici:parola@kamera/1" bekci   # ağ kamerası
```

Çıkmak için `q`. Olaylar `alarmlar/index.html` sayfasında birikir. Bütün seçenekler: `bekci --help`.

## Mimari

```mermaid
flowchart LR
    K[kaynak<br>kamera, dosya, ağ] --> B
    subgraph B[boru: karar veren kısım]
        M[model<br>YOLO] --> T[takipci + kalman]
        T --> N[nesne kuralı]
        M --> G[kavga]
        M --> C[kalabalık]
    end
    B --> D[defter<br>fotoğraf, CSV, sayfa]
    B --> E[gorsel<br>ekran]
```

Karar veren kısım kamerayı, ekranı ve diski bilmez. Bu yüzden kamera ve yapay zekâ modeli olmadan test edilebilir, YOLO yerine başka bir model takılabilir.

| Karar | Neden |
|---|---|
| Kalman filtresi sıfırdan, NumPy ile | Kişi bir direğin arkasına girince yerini tahmin etmek için. 30 satır, bağımlılık eklemeye değmez |
| Kavga için derin ağ yerine 6 özellikli lojistik regresyon | 300 kısa kliple büyük ağ ezberler. Bu model küçük, hızlı ve neye baktığı açıklanabilir |
| Yürüyenin kendi hızı çıkarılıyor | İlk sürüm karşılıklı yürüyenleri kavga sanıyordu |
| Her alarmda süre kuralı | Tek karelik hata görevliyi boşuna çağırmasın |

## Güvenlik ve gizlilik

- **Model dosyaları doğrulanır.** `.pt` dosyası içinde kod taşıyabilir. Hazır model sabit SHA-256 özetiyle kontrol edilir, kendi modelini eklerken `--silah-sha256` zorunludur.
- **Parola günlüğe yazılmaz.** Kamera adresindeki kullanıcı adı ve parola gizlenir.
- **Kayıtlar korunur.** Linux ve macOS'ta klasörü yalnızca programı çalıştıran kullanıcı açabilir. Olay sayfası betik çalıştırmaz, dışarıdan değiştirilmiş kayıtlar reddedilir.
- **İlgisiz kişiler gizlenir.** Olayla ilgisi olmayanların başı kayıtta bulanıklaştırılır. `-o` ile kaydedilen video bulanıklaştırılmaz.
- **Süreli saklama.** Kayıtlar 30 gün sonra, ayrıca 2000 olayı geçince en eskiden başlayarak silinir.
- **Yüz tanıma yoktur.** Kimlik, kıyafet ya da görünüş değerlendirilmez.

Gerçek bir yerde kullanmak için KVKK aydınlatması, hukuki dayanak ve yetkili onayı gerekir.

## Ne kadar iyi?

**Kavga.** [Surveillance Camera Fight](https://github.com/seymanurakti/fight-detection-surv-dataset) veri setindeki 300 klip (150 kavga, 150 normal). Aynı videodan kesilen klipler hiçbir zaman hem eğitimde hem testte yer almadı (5 kat, 10 tekrar). Klipler 2 saniyelik olduğu için ileri geri oynatılıp 8 saniyeye uzatıldı ve programın gerçek alarm kuralıyla ölçüldü:

| `--kavga-esik` | Yakalanan kavga | Normal klipte yanlış alarm |
|---|---|---|
| 0.5 | %61 | %14 |
| 0.7 | %49 | %8 |
| **0.8 (varsayılan)** | **%38** | **%3** |

AUC 0,78. Varsayılan ayar az yanlış alarm için seçildi.

**Tehlikeli nesne.** COCO128'de nesne bulunan 12 fotoğrafın 7'si yakalandı, bulunmayan 116 fotoğrafın 1'inde yanıldı. Hazır model aynı veri ailesiyle eğitildiği için gerçekte daha düşük olabilir.

**Takip.** Yapay sahnede, görünmeyen kişinin yeri ortalama 5,7 piksel hatayla tahmin edildi. Son görüldüğü yerde sayılsa hata 53,1 piksel olurdu.

**Hız.** Ekran kartsız, 2 çekirdekli bir makinede saniyede yaklaşık 5 kare.

## Bilinen sınırlar

- Kavgaların çoğunu kaçırabilir. Görevlinin yerini tutmaz, ona yardım eder.
- Spor, dans ve şakalaşma kavga sanılabilir. Pasta kesen kişiyle saldırganı ayıramaz.
- Hazır model tabanca ve tüfek tanımaz. Ayrı bir model eğitip `--silah-modeli` ile eklemek gerekir.
- Tek bir sokak videosuyla denendi. Gerçek kullanımdan önce kurulacağı yerin görüntüsüyle ölçülmelidir.

## Geliştirme

```bash
pip install -e ".[gelistirme]"
pytest           # testler, kapsam %90'ın altına düşerse başarısız olur
ruff check .     # kod düzeni ve güvenlik kuralları
mypy             # tip denetimi (strict)
bandit -r bekci  # güvenlik taraması
```

Aynı denetimler her gönderimde GitHub Actions ile Linux ve Windows'ta çalışır. Ölçümleri tekrarlamak için: `arac/kavga_egit.py` ve `arac/takip_olc.py`.

## Kaynaklar ve lisans

- Kavga veri seti: Ş. Aktı, G.A. Tataroğlu, H.K. Ekenel, "Vision-based Fight Detection from Surveillance Cameras", IPTA 2019
- Örnek sokak görüntüsü: OpenCV deposu, `samples/data/vtest.avi`
- Nesne tespiti: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0)

Proje, kullandığı YOLO kütüphanesi nedeniyle **AGPL-3.0** ile lisanslıdır. Yapay zekâ desteğiyle geliştirildi.
