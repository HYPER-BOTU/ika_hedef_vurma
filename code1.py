"""
Logitech Brio 4K (4096x2160 @ 30fps) ile 8-15m canli hedef tespiti.

Calistirma:   python hedef_kamera.py          (Brio'yu otomatik bulur)
              python hedef_kamera.py 2        (manuel port)

Tuslar:  ESC = cik    d = esikleme/odak penceresini ac/kapat    s = 4K fotograf kaydet
"""
import glob
import os
import sys
import time
import cv2
import numpy as np

GENISLIK, YUKSEKLIK = 4096, 2160
HEDEF_FPS = 30
ODAK = 0            # 0 = sonsuz odak (8-15m icin; d tusuyla canli ince ayar yapilabilir)

# 4K yerel esikleme ayarlari (d tusuyla canli degistirilebilir)
BLOK = 31           # 4K'da 8-15m hedef halkalari icin ideal pencere boyu (tek sayi)
C_DEGER = 10        # uzak mesafe kontrast esigi

# Takip ve performans ayarlari
MIN_ROI_PAY = 120   # 4K'da titresimle ROI'den cikmamak icin minimum yaricap payi (px)
ADAY_MAX = 15       # 2K on taramada incelenecek maksimum dairesel aday sayisi
YUMUSATMA = 0.5     # 0-1 arasi (dusuk = daha sakin, 1.0 = ham veri)
ONIZLEME_W = 1280   # ekranda gosterilecek pencere genisligi


# ---------------------------------------------------------------------------
# Hedef tespiti
# ---------------------------------------------------------------------------
def daire_mi(c, min_alan):
    a = cv2.contourArea(c)
    p = cv2.arcLength(c, True)
    if a < min_alan or p == 0:
        return False
    dairesellik = 4 * np.pi * a / (p * p)
    esik = 0.55 if a < 100 else 0.68
    return dairesellik > esik


def daire_olc(c):
    """Kontur icin (cx, cy, yaricap) dondurur; kucuk konturlarda guvenli calisir."""
    if len(c) >= 10:
        try:
            (x, y), (w, h), _ = cv2.fitEllipse(c)
            if w > 0 and h > 0 and max(w, h) / min(w, h) < 2.0:
                return x, y, (w + h) / 4.0
        except cv2.error:
            pass
    m = cv2.moments(c)
    (cx, cy), r = cv2.minEnclosingCircle(c)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    return cx, cy, r


def on_isle(kare, blok, c_deger, keskinlestir=False):
    """Kirmizi izgarayi bastirir, ince halkalari koruyarak ikili goruntu uretir."""
    gri = kare.max(axis=2)
    bulanik = cv2.GaussianBlur(gri, (3, 3), 0)
    if keskinlestir:
        gri = cv2.addWeighted(gri, 1.35, bulanik, -0.35, 0)
    else:
        gri = bulanik

    blok = max(3, int(blok) | 1)
    return cv2.adaptiveThreshold(
        gri, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, blok, c_deger
    )


def _halka_ara(ikili, olcek=1):
    """Ic ice 3 dairesel kontur (siyah-beyaz-siyah) arar; en iyi eslesmeyi dondurur."""
    konturlar, hiy = cv2.findContours(ikili, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hiy is None:
        return None, konturlar
    hiy = hiy[0]

    s2 = olcek * olcek
    min_dis = 30 * s2
    min_delik = 10 * s2
    min_orta = 3 * s2

    en_iyi = None
    for i, c in enumerate(konturlar):
        if not daire_mi(c, min_dis):
            continue
        x1, y1, r1 = daire_olc(c)
        if r1 <= 0:
            continue

        delik = hiy[i][2]
        while delik >= 0:
            if daire_mi(konturlar[delik], min_delik):
                _, _, r2 = daire_olc(konturlar[delik])
                if r2 > 0 and 1.15 < r1 / r2 < 2.05:
                    orta = hiy[delik][2]
                    while orta >= 0:
                        if daire_mi(konturlar[orta], min_orta):
                            x3, y3, r3 = daire_olc(konturlar[orta])
                            if r3 > 0 and 1.3 < r2 / r3 < 3.0:
                                maks_sapma = max(2.5 * olcek, 0.20 * r1)
                                if np.hypot(x1 - x3, y1 - y3) <= maks_sapma:
                                    skor = abs(r1 / r2 - 1.5) + abs(r2 / r3 - 2.0)
                                    if en_iyi is None or skor < en_iyi[0]:
                                        en_iyi = (skor, (x3, y3), r1, c)
                        orta = hiy[orta][0]
            delik = hiy[delik][0]

    return en_iyi, konturlar


def hedef_bul_yama(yama, blok, c_deger, olcek=1):
    """Tek bir ROI veya aday yamasinda hedef arar."""
    if olcek > 1:
        calisma = cv2.resize(yama, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_CUBIC)
        ikili = on_isle(calisma, blok * olcek, c_deger, keskinlestir=True)
        en_iyi, _ = _halka_ara(ikili, olcek=olcek)
        if en_iyi is None:
            return None, ikili
        skor, (cx, cy), r, kontur = en_iyi
        kontur = np.round(kontur.astype(np.float32) / olcek).astype(np.int32)
        return (skor, (cx / olcek, cy / olcek), r / olcek, kontur), ikili

    ikili = on_isle(yama, blok, c_deger, keskinlestir=False)
    en_iyi, _ = _halka_ara(ikili, olcek=1)
    return en_iyi, ikili


def tam_kare_ara(kare, blok, c_deger):
    """
    4K karede hizli 2x kucultulmus on tarama yapar; hedef veya dairesel aday
    bulundugunda ham 4K kesitten gercek piksel dogrulamasi gerceklestirir.
    """
    H, W = kare.shape[:2]
    olcek = 2 if W > 2048 else 1

    if olcek > 1:
        kucuk = cv2.resize(kare, (W // olcek, H // olcek), interpolation=cv2.INTER_AREA)
        k_blok = max(3, (blok // olcek) | 1)
    else:
        kucuk = kare
        k_blok = blok

    ikili = on_isle(kucuk, k_blok, c_deger, keskinlestir=False)
    en_iyi, konturlar = _halka_ara(ikili, olcek=1)

    # 1) On taramada hedef dogrudan bulunduysa ham 4K kesitte hassaslastir
    if en_iyi is not None:
        _, (cx, cy), r, kontur = en_iyi
        if olcek == 1:
            return ((cx, cy), r, kontur), ikili

        nx, ny, nr = cx * olcek, cy * olcek, r * olcek
        pad = max(40, int(nr * 2.2))
        x0, y0 = max(0, int(nx) - pad), max(0, int(ny) - pad)
        x1, y1 = min(W, int(nx) + pad), min(H, int(ny) + pad)
        yama = kare[y0:y1, x0:x1]
        if yama.size:
            hassas, yama_ikili = hedef_bul_yama(yama, blok, c_deger, olcek=1)
            if hassas is not None:
                _, (hx, hy), hr, hk = hassas
                hk = hk + np.array([x0, y0], dtype=np.int32)
                return ((hx + x0, hy + y0), hr, hk), yama_ikili
        return ((nx, ny), nr, kontur * olcek), ikili

    # 2) On taramada ic halkalar karistiysa dairesel adaylari ham 4K'da incele
    if not konturlar:
        return None, ikili

    adaylar = []
    for c in konturlar:
        a = cv2.contourArea(c)
        if not (25 <= a <= 6000):
            continue
        p = cv2.arcLength(c, True)
        if p == 0:
            continue
        d = 4 * np.pi * a / (p * p)
        if d > 0.55:
            adaylar.append((d, c))
    adaylar.sort(key=lambda item: item[0], reverse=True)

    en_iyi_aday = None
    son_ikili = ikili
    for _, c in adaylar[:ADAY_MAX]:
        bx, by, bw, bh = cv2.boundingRect(c)
        bx, by, bw, bh = bx * olcek, by * olcek, bw * olcek, bh * olcek
        pad = max(24, max(bw, bh) // 2)
        x0, y0 = max(0, bx - pad), max(0, by - pad)
        x1, y1 = min(W, bx + bw + pad), min(H, by + bh + pad)
        yama = kare[y0:y1, x0:x1]
        if yama.size == 0:
            continue

        # Aday 4K'da bile cok kucukse (ornegin >15m) 2x buyut, degilse dogal 4K kullan
        yama_olcek = 2 if max(bw, bh) < 36 else 1
        bulunan, yama_ikili = hedef_bul_yama(yama, blok, c_deger, olcek=yama_olcek)
        if bulunan is not None:
            skor, (cx, cy), r, kontur = bulunan
            if en_iyi_aday is None or skor < en_iyi_aday[0]:
                kontur = kontur + np.array([x0, y0], dtype=np.int32)
                en_iyi_aday = (skor, (cx + x0, cy + y0), r, kontur)
                son_ikili = yama_ikili

    if en_iyi_aday is not None:
        return (en_iyi_aday[1], en_iyi_aday[2], en_iyi_aday[3]), son_ikili
    return None, ikili


# ---------------------------------------------------------------------------
# Kamera (sabit /dev/v4l/by-id yolu + 4K MJPG)
# ---------------------------------------------------------------------------
def kamera_yolu_bul():
    if len(sys.argv) > 1:
        return int(sys.argv[1])
    adaylar = sorted(glob.glob("/dev/v4l/by-id/*BRIO*video-index0"))
    if not adaylar:
        adaylar = sorted(glob.glob("/dev/v4l/by-id/*Logitech*video-index0"))
    if adaylar:
        return os.path.realpath(adaylar[0])
    return 0


def kamera_ac():
    kaynak = kamera_yolu_bul()
    cap = cv2.VideoCapture(kaynak, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, GENISLIK)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, YUKSEKLIK)
    cap.set(cv2.CAP_PROP_FPS, HEDEF_FPS)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.read()
    cap.set(cv2.CAP_PROP_FOCUS, ODAK)
    if not cap.isOpened():
        sys.exit(f"Kamera acilamadi ({kaynak}). 'ls -l /dev/v4l/by-id/' ciktisini kontrol edin.")
    g = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    y = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f = cap.get(cv2.CAP_PROP_FPS)
    print(f"Kamera acildi ({kaynak}): {g}x{y} @ {f:.0f}fps | odak={ODAK}")
    return cap


def main():
    cap = kamera_ac()
    debug = False
    son_zaman = time.time()
    fps = 0.0
    roi = None
    kayip = 0
    yumusak = None
    son_r = None
    aktif_blok, aktif_c, son_odak = BLOK, C_DEGER, ODAK

    while True:
        ok, kare = cap.read()
        if not ok:
            print("Kare alinamadi")
            break
        H, W = kare.shape[:2]
        k = max(1.0, W / 1280.0)        # 4K'da yazi ve cizgilerin okunakli kalmasi icin

        if debug:
            aktif_blok = max(3, cv2.getTrackbarPos("blok", "esik") | 1)
            aktif_c = cv2.getTrackbarPos("C", "esik")
            yeni_odak = cv2.getTrackbarPos("odak", "esik")
            if yeni_odak != son_odak:
                cap.set(cv2.CAP_PROP_FOCUS, yeni_odak)
                son_odak = yeni_odak

        # --- Dogal 4K ROI takibi
        sonuc, ox, oy = None, 0, 0
        if roi is not None:
            x, y, w, h = roi
            parca = kare[y:y + h, x:x + w]
            if parca.size:
                roi_olcek = 2 if (son_r is not None and son_r < 14) else 1
                bulunan, ikili = hedef_bul_yama(parca, aktif_blok, aktif_c, olcek=roi_olcek)
                if bulunan is not None:
                    sonuc = bulunan[1:]
                    ox, oy = x, y

        if sonuc is None:
            sonuc, ikili = tam_kare_ara(kare, aktif_blok, aktif_c)
            ox, oy = 0, 0

        if sonuc is not None:
            (cx, cy), r, kontur = sonuc
            cx, cy = cx + ox, cy + oy
            kontur = kontur + np.array([ox, oy], dtype=np.int32)
            kayip = 0

            if yumusak is None or np.hypot(cx - yumusak[0], cy - yumusak[1]) > max(30, r * 2):
                yumusak = (cx, cy, r)
            else:
                sx, sy, sr = yumusak
                yumusak = (
                    YUMUSATMA * cx + (1 - YUMUSATMA) * sx,
                    YUMUSATMA * cy + (1 - YUMUSATMA) * sy,
                    YUMUSATMA * r + (1 - YUMUSATMA) * sr,
                )
            cx, cy, r = yumusak
            son_r = r

            m = max(MIN_ROI_PAY, int(r * 4))
            x0, y0 = max(0, int(cx) - m), max(0, int(cy) - m)
            x1, y1 = min(W, int(cx) + m), min(H, int(cy) + m)
            roi = (x0, y0, x1 - x0, y1 - y0)

            kalinlik = max(2, int(2 * k))
            cv2.rectangle(kare, (x0, y0), (x1, y1), (255, 200, 0), max(1, int(k)))
            cv2.drawContours(kare, [kontur], -1, (0, 255, 0), kalinlik)
            cv2.drawMarker(kare, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, int(20 * k), kalinlik)
            hata_x, hata_y = cx - W / 2, cy - H / 2
            yazi = f"HEDEF  merkez=({cx:.1f},{cy:.1f})  r={r:.1f}px  hata=({hata_x:+.0f},{hata_y:+.0f})"
            cv2.putText(kare, yazi, (int(20 * k), int(45 * k)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85 * k, (0, 255, 0), kalinlik)
        else:
            kayip += 1
            if kayip > 5:
                roi = None
                yumusak = None
                son_r = None
            cv2.putText(kare, "HEDEF YOK", (int(20 * k), int(45 * k)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85 * k, (0, 0, 255), max(2, int(2 * k)))

        # Nisan noktasi
        cv2.drawMarker(kare, (W // 2, H // 2), (255, 255, 0), cv2.MARKER_TILTED_CROSS, int(24 * k), max(2, int(2 * k)))

        # FPS
        simdi = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(simdi - son_zaman, 1e-6))
        son_zaman = simdi
        cv2.putText(kare, f"FPS {fps:.0f} ({W}x{H})", (int(20 * k), H - int(25 * k)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8 * k, (255, 255, 255), max(2, int(2 * k)))

        # Ekrana sigan onizleme
        onizleme_w = min(W, ONIZLEME_W)
        onizleme_h = int(H * (onizleme_w / W))
        cv2.imshow("Hedef", cv2.resize(kare, (onizleme_w, onizleme_h)))

        if debug:
            ih, iw = ikili.shape[:2]
            if iw > 960:
                goster = cv2.resize(ikili, (960, int(ih * (960 / iw))))
            else:
                goster = ikili
            cv2.imshow("esik", goster)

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
                cv2.createTrackbar("blok", "esik", aktif_blok, 101, lambda v: None)
                cv2.createTrackbar("C", "esik", aktif_c, 40, lambda v: None)
                cv2.createTrackbar("odak", "esik", son_odak, 255, lambda v: None)
            else:
                cv2.destroyWindow("esik")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()