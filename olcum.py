"""Nesne tespiti ölçümleri: IoU, eşleştirme, precision / recall / F1.

Bu dosya ek paket gerektirmez. Kutular (x1, y1, x2, y2) biçimindedir.
"""


def yolo_kutusunu_cevir(x_merkez, y_merkez, genislik, yukseklik):
    """YOLO'nun merkez + boyut biçimini köşe biçimine çevirir."""
    return (
        x_merkez - genislik / 2,
        y_merkez - yukseklik / 2,
        x_merkez + genislik / 2,
        y_merkez + yukseklik / 2,
    )


def etiketleri_oku(dosya, sinif_no):
    """YOLO etiket dosyasından yalnızca istenen sınıfın kutularını okur.

    Satır biçimi: sınıf x_merkez y_merkez genişlik yükseklik (0-1 arası oran).
    """
    kutular = []
    with open(dosya, encoding="utf-8") as f:
        for satir in f:
            parcalar = satir.split()
            if not parcalar:
                continue
            if len(parcalar) != 5:
                raise ValueError(f"{dosya}: 5 değer bekleniyordu: {satir.strip()}")
            if int(parcalar[0]) == sinif_no:
                kutular.append(yolo_kutusunu_cevir(*map(float, parcalar[1:])))
    return kutular


def alan(kutu):
    x1, y1, x2, y2 = kutu
    return max(0, x2 - x1) * max(0, y2 - y1)


def iou(a, b):
    """Kesişim alanı / birleşim alanı. 0: hiç örtüşmüyor, 1: aynı kutu."""
    kesisim = alan((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    birlesim = alan(a) + alan(b) - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


def eslestir(tahminler, gercekler, iou_esigi=0.5):
    """Bir görüntüdeki tahminleri gerçek kutularla eşleştirir.

    tahminler: (güven, kutu) listesi, gercekler: kutu listesi.
    En güvenli tahminden başlanır. Her gerçek kutu en fazla bir kez eşleşir;
    aynı araca verilen ikinci kutu bu yüzden yanlış pozitif sayılır.
    Dönen değer: (doğru pozitif, yanlış pozitif, yanlış negatif)
    """
    bostakiler = list(gercekler)
    dogru = 0
    for _, kutu in sorted(tahminler, key=lambda t: t[0], reverse=True):
        if not bostakiler:
            break
        en_iyi = max(bostakiler, key=lambda gercek: iou(kutu, gercek))
        if iou(kutu, en_iyi) >= iou_esigi:
            bostakiler.remove(en_iyi)
            dogru += 1
    return dogru, len(tahminler) - dogru, len(bostakiler)


def metrikler(dogru, yanlis_pozitif, yanlis_negatif):
    """Precision, recall ve F1 hesaplar. Payda sıfırsa sonuç 0 kabul edilir."""
    tahmin_sayisi = dogru + yanlis_pozitif
    gercek_sayisi = dogru + yanlis_negatif
    precision = dogru / tahmin_sayisi if tahmin_sayisi else 0.0
    recall = dogru / gercek_sayisi if gercek_sayisi else 0.0
    toplam = precision + recall
    f1 = 2 * precision * recall / toplam if toplam else 0.0
    return precision, recall, f1
