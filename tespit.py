"""Görüntü, klasör veya videoda araçları bulur; kutulu çıktıyı ve sayıları kaydeder.

Örnek: python tespit.py trafik.mp4 --siniflar car bus --guven 0.4
"""
import argparse
import csv
from pathlib import Path

ARAC_SINIFLARI = ["car", "bus", "truck", "motorcycle"]


def modeli_yukle(model_adi):
    # ultralytics ağır bir paket; yalnızca gerçekten gerektiğinde yüklenir.
    from ultralytics import YOLO

    return YOLO(model_adi)


def sinif_numaralari(model, sinif_adlari):
    """Sınıf adlarını modelin kullandığı numaralara çevirir (COCO'da car = 2)."""
    ad_no = {ad: no for no, ad in model.names.items()}
    eksik = [ad for ad in sinif_adlari if ad not in ad_no]
    if eksik:
        raise SystemExit(f"Model bu sınıfları tanımıyor: {', '.join(eksik)}")
    return [ad_no[ad] for ad in sinif_adlari]


def tespit_et(kaynak, model_adi, siniflar, guven, cikti):
    model = modeli_yukle(model_adi)
    numaralar = sinif_numaralari(model, siniflar)

    # stream=True: kareler tek tek işlenir, uzun videoda bellek dolmaz.
    # save=True: kutuları çizilmiş görüntü veya videoyu ultralytics kaydeder.
    sonuclar = model.predict(
        source=str(kaynak),
        classes=numaralar,
        conf=guven,
        stream=True,
        save=True,
        project=str(cikti.parent),
        name=cikti.name,
        exist_ok=True,
        verbose=False,
    )

    cikti.mkdir(parents=True, exist_ok=True)
    csv_yolu = cikti / "sayilar.csv"
    kare_sayaci = {}  # dosya adı -> o dosyada işlenen kare sayısı
    with open(csv_yolu, "w", newline="", encoding="utf-8") as f:
        yazici = csv.writer(f)
        yazici.writerow(["dosya", "kare", *siniflar, "toplam"])
        for sonuc in sonuclar:
            dosya = Path(sonuc.path).name
            kare_sayaci[dosya] = kare_sayaci.get(dosya, 0) + 1
            bulunanlar = [int(no) for no in sonuc.boxes.cls.tolist()]
            sayilar = [bulunanlar.count(no) for no in numaralar]
            yazici.writerow([dosya, kare_sayaci[dosya], *sayilar, sum(sayilar)])

    print(f"{sum(kare_sayaci.values())} kare işlendi.")
    print(f"Çıktı klasörü: {cikti}")


def main():
    p = argparse.ArgumentParser(description="Hazır YOLO modeliyle araç tespiti")
    p.add_argument("kaynak", type=Path, help="görüntü, klasör veya video yolu")
    p.add_argument("--model", default="yolov8n.pt", help="COCO ile eğitilmiş YOLO modeli")
    p.add_argument("--siniflar", nargs="+", default=["car"], choices=ARAC_SINIFLARI)
    p.add_argument("--guven", type=float, default=0.25, help="güven eşiği (0-1)")
    p.add_argument("--cikti", type=Path, default=Path("cikti"), help="çıktı klasörü")
    a = p.parse_args()

    if not a.kaynak.exists():
        p.error(f"kaynak bulunamadı: {a.kaynak}")
    siniflar = list(dict.fromkeys(a.siniflar))  # tekrar yazılan sınıfı at
    tespit_et(a.kaynak, a.model, siniflar, a.guven, a.cikti.resolve())


if __name__ == "__main__":
    main()
