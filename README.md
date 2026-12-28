# YOLO ile Araba Tespiti

Fotoğraf veya videodaki arabaları bulup kutu içine alan ve her karede kaç araba olduğunu CSV dosyasına yazan bir proje. İstenirse otobüs, kamyon ve motosiklet de arıyor.

Modeli ben eğitmedim, Ultralytics'in hazır YOLOv8n modelini kullandım. Buradaki kod tespit, sayım ve ölçüm kısmı.

## Sonuçlar

**Araba fotoğrafları:** 100 görüntünün 96'sında araba buldu. Kaçırdıklarının en az üçü gerçek fotoğraf değil, çizim ve marka logosuydu.

**Drone görüntüleri:** VisDrone veri setinden bir videonun 28 karesinde (390 araç) ölçtüm:

| Ölçü | Değer |
|---|---|
| Kesinlik | 0,890 |
| Duyarlılık | 0,436 |
| F1 | 0,585 |

Yakından çekilmiş arabalarda iyi çalışıyor. Yukarıdan çekilen görüntülerde arabalar küçük kaldığı için yarısından fazlasını kaçırıyor.

## Çalıştırma

```
pip install -r requirements.txt

python tespit.py trafik.mp4
python tespit.py resimler/ --siniflar car bus truck motorcycle --guven 0.4
```

Model dosyası ilk çalıştırmada kendiliğinden iniyor. Sonuçlar `cikti/` klasörüne kaydediliyor.

Etiketli görüntülerin varsa başarıyı ölçmek için:

```
python degerlendir.py veri/images veri/labels --etiket-no 0
```

`--etiket-no`, arabanın etiket dosyalarındaki numarası.

## Dosyalar

- `tespit.py`: arabaları bulur, kutuları çizer, sayıları kaydeder
- `degerlendir.py`: kesinlik, duyarlılık ve F1 hesaplar
- `olcum.py`: ölçüm fonksiyonları
- `testler.py`: ölçüm fonksiyonlarının testleri

## Eksikler

- Araç takibi yok. Videoda aynı araba her karede yeniden sayılıyor.
- Drone ölçümü tek bir videodan, başka görüntülerde sonuç değişebilir.
- Drone görüntüleri için modeli ayrıca eğitmek gerekir, bunu yapmadım.

Model ve kütüphane: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Drone verisi: [VisDrone](https://github.com/VisDrone/VisDrone-Dataset).
