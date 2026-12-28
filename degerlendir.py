"""YOLO biçiminde etiketli görüntülerde precision, recall ve F1 hesaplar.

Örnek: python degerlendir.py veri/images veri/labels --etiket-no 0
"""
import argparse
from pathlib import Path

from olcum import eslestir, etiketleri_oku, metrikler
from tespit import ARAC_SINIFLARI, modeli_yukle, sinif_numaralari

GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp"}


def tahmin_et(model, goruntu, sinif_no, guven):
    """Bir görüntüdeki tahminleri (güven, kutu) listesi olarak döndürür."""
    sonuc = model.predict(str(goruntu), classes=[sinif_no], conf=guven, verbose=False)[0]
    # xyxyn: 0-1 arasına oranlanmış köşeler; etiketlerle aynı ölçekte.
    return list(zip(sonuc.boxes.conf.tolist(), sonuc.boxes.xyxyn.tolist()))


def main():
    p = argparse.ArgumentParser(description="Tek sınıf için tespit başarısını ölçer")
    p.add_argument("goruntuler", type=Path, help="görüntü klasörü")
    p.add_argument("etiketler", type=Path, help="YOLO .txt etiket klasörü")
    p.add_argument("--etiket-no", type=int, required=True,
                   help="ölçülen sınıfın ETİKET dosyalarındaki numarası")
    p.add_argument("--sinif", default="car", choices=ARAC_SINIFLARI,
                   help="ölçülen sınıfın modeldeki adı")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--guven", type=float, default=0.25, help="güven eşiği (0-1)")
    p.add_argument("--iou", type=float, default=0.5, help="eşleşme için en düşük IoU")
    a = p.parse_args()

    for klasor in (a.goruntuler, a.etiketler):
        if not klasor.is_dir():
            p.error(f"klasör bulunamadı: {klasor}")
    goruntuler = sorted(
        d for d in a.goruntuler.iterdir() if d.suffix.lower() in GORUNTU_UZANTILARI
    )
    if not goruntuler:
        p.error(f"klasörde görüntü yok: {a.goruntuler}")

    model = modeli_yukle(a.model)
    sinif_no = sinif_numaralari(model, [a.sinif])[0]

    dogru = yanlis_pozitif = yanlis_negatif = etiketsiz = 0
    for goruntu in goruntuler:
        etiket = a.etiketler / f"{goruntu.stem}.txt"
        if etiket.exists():
            gercekler = etiketleri_oku(etiket, a.etiket_no)
        else:  # YOLO'da etiket dosyası olmayan görüntü "nesne yok" demektir.
            gercekler = []
            etiketsiz += 1
        tahminler = tahmin_et(model, goruntu, sinif_no, a.guven)
        d, yp, yn = eslestir(tahminler, gercekler, a.iou)
        dogru += d
        yanlis_pozitif += yp
        yanlis_negatif += yn

    precision, recall, f1 = metrikler(dogru, yanlis_pozitif, yanlis_negatif)
    print(f"Görüntü: {len(goruntuler)} (etiket dosyası olmayan: {etiketsiz})")
    print(f"Doğru pozitif: {dogru}  Yanlış pozitif: {yanlis_pozitif}  "
          f"Yanlış negatif: {yanlis_negatif}")
    print(f"Precision: {precision:.3f}  Recall: {recall:.3f}  F1: {f1:.3f}")
    if dogru + yanlis_negatif == 0:
        print("Uyarı: bu numarayla hiç etiket bulunamadı, --etiket-no değerini kontrol et.")


if __name__ == "__main__":
    main()
