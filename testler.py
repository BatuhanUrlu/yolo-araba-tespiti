"""olcum.py'yi elle hesaplanmış cevaplarla sınar. Çalıştır: python testler.py"""
import tempfile
from math import isclose
from pathlib import Path

from olcum import eslestir, etiketleri_oku, iou, metrikler, yolo_kutusunu_cevir

KUTU = (0, 0, 10, 10)
UZAK = (50, 50, 60, 60)


def test_iou():
    assert iou(KUTU, KUTU) == 1
    assert iou(KUTU, UZAK) == 0
    assert iou(KUTU, (10, 0, 20, 10)) == 0  # yalnızca kenarları değiyor
    # Kesişim 5x10 = 50, birleşim 100 + 100 - 50 = 150
    assert isclose(iou(KUTU, (5, 0, 15, 10)), 50 / 150)
    # Biri diğerinin içinde: 25 / 100
    assert isclose(iou(KUTU, (0, 0, 5, 5)), 0.25)
    assert iou((1, 1, 1, 1), (1, 1, 1, 1)) == 0  # alansız kutu, sıfıra bölme yok


def test_yolo_cevirme():
    beklenen = (0.4, 0.3, 0.6, 0.7)
    sonuc = yolo_kutusunu_cevir(0.5, 0.5, 0.2, 0.4)
    assert all(isclose(s, b) for s, b in zip(sonuc, beklenen))


def test_etiket_okuma():
    with tempfile.TemporaryDirectory() as klasor:
        dosya = Path(klasor) / "ornek.txt"
        dosya.write_text("0 0.5 0.5 1 1\n3 0.2 0.2 0.1 0.1\n\n", encoding="utf-8")
        assert etiketleri_oku(dosya, 0) == [(0, 0, 1, 1)]  # 3 numaralı sınıf alınmaz
        assert etiketleri_oku(dosya, 7) == []


def test_eslestirme():
    assert eslestir([(0.9, KUTU)], [KUTU]) == (1, 0, 0)
    assert eslestir([(0.9, UZAK)], [KUTU]) == (0, 1, 1)
    assert eslestir([], [KUTU, UZAK]) == (0, 0, 2)
    assert eslestir([(0.9, KUTU)], []) == (0, 1, 0)
    # Aynı araca iki kutu: biri doğru, diğeri yanlış pozitif
    assert eslestir([(0.9, KUTU), (0.8, KUTU)], [KUTU]) == (1, 1, 0)


def test_iou_esigi():
    yarim = (0, 0, 10, 5)  # KUTU ile IoU tam 0.5
    assert eslestir([(0.9, yarim)], [KUTU], 0.5) == (1, 0, 0)
    assert eslestir([(0.9, yarim)], [KUTU], 0.51) == (0, 1, 1)


def test_once_guvenli_tahmin():
    # B ile IoU'su 0.9 olan kutu daha güvenli, B'yi o alır.
    # Diğer tahmin yalnızca B'ye uyuyor (IoU 0.6), açıkta kalır.
    b = (0, 0, 10, 10)
    tahminler = [(0.5, (0, 0, 10, 6)), (0.9, (0, 0, 10, 9))]
    assert eslestir(tahminler, [b, UZAK]) == (1, 1, 1)


def test_metrikler():
    # 6 doğru, 2 fazladan, 4 kaçan: P = 6/8, R = 6/10, F1 = 2*0.75*0.6/1.35
    p, r, f1 = metrikler(6, 2, 4)
    assert isclose(p, 0.75) and isclose(r, 0.6) and isclose(f1, 2 / 3)
    assert metrikler(5, 0, 0) == (1, 1, 1)
    assert metrikler(0, 0, 0) == (0, 0, 0)


if __name__ == "__main__":
    testler = [f for ad, f in list(globals().items()) if ad.startswith("test_")]
    for test in testler:
        test()
        print(f"geçti: {test.__name__}")
    print(f"{len(testler)} testin hepsi geçti.")
