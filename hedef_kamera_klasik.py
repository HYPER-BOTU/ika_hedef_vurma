"""
Logitech kamerayla canli hedef tespiti (klasik yontem, sadece OpenCV).

Calistirma:   python hedef_kamera.py          (kamera 0)
              python hedef_kamera.py 2        (kamera 2)

Tuslar:  ESC = cik    d = esikleme penceresini ac/kapat    s = fotograf kaydet
"""
import sys
import time
import cv2
import numpy as np

KAMERA = int(sys.argv[1]) if len(sys.argv) > 1 else 0
GENISLIK, YUKSEKLIK = 1920, 1080

# Esikleme ayarlari (d tusuyla acilan pencereden canli degistirilebilir)
BLOK = 51     # adaptif esik pencere boyu (tek sayi)
C_DEGER = 15  # ne kadar koyu olunca "siyah" sayilsin


# ---------------------------------------------------------------------------
# Hedef tespiti
# ---------------------------------------------------------------------------
def daire_mi(c, min_alan):
    a = cv2.contourArea(c)
    p = cv2.arcLength(c, True)
    if a < min_alan or p == 0 or len(c) < 5:
        return False
    return 4 * np.pi * a / (p * p) > 0.70          # tam daire = 1.0


def hedef_bul(kare, blok, c_deger):
    """Hedef merkezini (x, y), dis yaricapi ve konturu dondurur; yoksa None."""
    gri = kare.max(axis=2)                          # kirmizi izgara koyu cikmasin
    gri = cv2.GaussianBlur(gri, (5, 5), 0)
    ikili = cv2.adaptiveThreshold(gri, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, blok, c_deger)
    ikili = cv2.morphologyEx(ikili, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    konturlar, hiy = cv2.findContours(ikili, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hiy is None:
        return None, ikili
    hiy = hiy[0]

    en_iyi = None
    for i, c in enumerate(konturlar):
        if not daire_mi(c, 30):
            continue
        delik = hiy[i][2]                            # icindeki beyaz halka
        if delik < 0 or not daire_mi(konturlar[delik], 15):
            continue
        orta = hiy[delik][2]                         # onun icindeki siyah disk
        if orta < 0 or not daire_mi(konturlar[orta], 5):
            continue

        (x1, y1), (w1, h1), _ = cv2.fitEllipse(c)
        (_, _), (w2, h2), _ = cv2.fitEllipse(konturlar[delik])
        (x3, y3), (w3, h3), _ = cv2.fitEllipse(konturlar[orta])
        r1, r2, r3 = (w1 + h1) / 4, (w2 + h2) / 4, (w3 + h3) / 4

        if np.hypot(x1 - x3, y1 - y3) > 0.15 * r1:  # ayni merkezli mi?
            continue
        if not (1.2 < r1 / r2 < 1.9 and 1.4 < r2 / r3 < 2.8):   # 3:2:1 orani
            continue
        skor = abs(r1 / r2 - 1.5) + abs(r2 / r3 - 2.0)
        if en_iyi is None or skor < en_iyi[0]:
            en_iyi = (skor, (x3, y3), r1, c)

    if en_iyi is None:
        return None, ikili
    return en_iyi[1:], ikili


# ---------------------------------------------------------------------------
# Kamera
# ---------------------------------------------------------------------------
def kamera_ac():
    cap = cv2.VideoCapture(KAMERA, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 1080p'de hiz icin
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, GENISLIK)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, YUKSEKLIK)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)               # odak sabit kalsin
    if not cap.isOpened():
        sys.exit(f"Kamera {KAMERA} acilamadi. 'ls /dev/video*' ile numarayi kontrol edin.")
    g = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    y = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Kamera {KAMERA} acildi: {g}x{y}")
    return cap


def main():
    cap = kamera_ac()
    debug = False
    son_zaman = time.time()
    fps = 0.0
    roi = None              # hedefin son goruldugu bolge (x, y, w, h)
    kayip = 0               # kac karedir hedef yok

    while True:
        ok, kare = cap.read()
        if not ok:
            print("Kare alinamadi")
            break
        H, W = kare.shape[:2]

        if debug:
            blok = max(3, cv2.getTrackbarPos("blok", "esik") | 1)
            c_deger = cv2.getTrackbarPos("C", "esik")
        else:
            blok, c_deger = BLOK, C_DEGER

        # --- ROI takibi: once hedefin son yerinin etrafina bak, bulamazsan tum kareye
        sonuc, ox, oy = None, 0, 0
        if roi is not None:
            x, y, w, h = roi
            parca = kare[y:y + h, x:x + w]
            if parca.size:
                sonuc, ikili = hedef_bul(parca, blok, c_deger)
                ox, oy = x, y
        if sonuc is None:
            sonuc, ikili = hedef_bul(kare, blok, c_deger)
            ox, oy = 0, 0

        if sonuc is not None:
            (cx, cy), r, kontur = sonuc
            cx, cy = cx + ox, cy + oy
            kontur = kontur + np.array([ox, oy])
            kayip = 0
            m = int(r * 3)                               # hedefin 3 kati kadar pay
            roi = (max(0, int(cx) - m), max(0, int(cy) - m), 2 * m, 2 * m)

            cv2.drawContours(kare, [kontur], -1, (0, 255, 0), 3)
            cv2.drawMarker(kare, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
            hata_x, hata_y = cx - W / 2, cy - H / 2      # simdilik nisan noktasi = ekran ortasi
            yazi = f"HEDEF  merkez=({cx:.1f},{cy:.1f})  r={r:.0f}px  hata=({hata_x:+.0f},{hata_y:+.0f})"
            cv2.putText(kare, yazi, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
        else:
            kayip += 1
            if kayip > 5:
                roi = None                               # tum karede aramaya don
            cv2.putText(kare, "HEDEF YOK", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

        # nisan noktasi (simdilik ekran ortasi; kalibrasyondan sonra degisecek)
        cv2.drawMarker(kare, (W // 2, H // 2), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 30, 2)

        # FPS
        simdi = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(simdi - son_zaman, 1e-6))
        son_zaman = simdi
        cv2.putText(kare, f"FPS {fps:.0f}", (20, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Hedef", cv2.resize(kare, (W // 2, H // 2)))
        if debug:
            cv2.imshow("esik", cv2.resize(ikili, (ikili.shape[1] // 2, ikili.shape[0] // 2)))

        tus = cv2.waitKey(1) & 0xFF
        if tus == 27:
            break
        elif tus == ord("s"):
            ad = f"kayit_{int(time.time())}.png"
            cv2.imwrite(ad, kare)
            print(ad, "kaydedildi")
        elif tus == ord("d"):
            debug = not debug
            if debug:
                cv2.namedWindow("esik")
                cv2.createTrackbar("blok", "esik", BLOK, 151, lambda v: None)
                cv2.createTrackbar("C", "esik", C_DEGER, 50, lambda v: None)
            else:
                cv2.destroyWindow("esik")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
