"""
Logitech Brio 4K - SADECE YOLO ile hedef tespiti.

- Hedef merkezi = YOLO kutusunun merkezi
- YOLO tum karede bulamazsa, hedefin son goruldugu yerin (yoksa goruntu ortasinin)
  cevresine yakinlastirip tekrar bakar (YOLO-ZOOM) -> uzak/kucuk hedef icin
- Hedef bulunamayan kareler 'hatalar/' klasorune kaydedilir (saniyede en fazla 1)

Calistirma:   python3 yolo_hedef.py          (Brio'yu otomatik bulur)
              python3 yolo_hedef.py 3        (manuel kamera numarasi)

Tuslar:  ESC = cik    s = fotograf kaydet    h = hata kaydini ac/kapat
         z = YOLO-ZOOM ac/kapat
"""
import glob
import os
import sys
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# --- Kamera ---
GENISLIK, YUKSEKLIK = 4096, 2160   # FPS cok dusukse 1920, 1080 yapin
HEDEF_FPS = 30
ODAK = 0                           # 0 = sonsuz odak
ONIZLEME_W = 1280                  # ekrandaki pencere genisligi

# --- YOLO ---
MODEL_YOLU = "best.pt"
YOLO_IMGSZ = 1280                  # model 1280 ile egitildi
YOLO_CONF = 0.40                   # guven esigi
YAKIN_TARAMA = True                # bulamazsa yakinlastirilmis ikinci tarama
YAKIN_KIRPMA = 0.5                 # ikinci taramada karenin ne kadari (0.5 = yarisi)

# --- Nisan / atis ---
YUMUSATMA = 0.5                    # 0-1 (dusuk = daha sakin ama gecikmeli)
ATIS_TOLERANS_PX = 15              # merkez nisan noktasina bu kadar yakinsa ATIS HAZIR
HATA_KAYDI = True

CIHAZ = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# YOLO
# ---------------------------------------------------------------------------
def _yolo_calistir(model, girdi):
    sonuc = model.predict(girdi, imgsz=YOLO_IMGSZ, conf=YOLO_CONF,
                          device=CIHAZ, half=USE_HALF, verbose=False)[0]
    if sonuc.boxes is None or len(sonuc.boxes) == 0:
        return None
    i = int(sonuc.boxes.conf.argmax())
    x1, y1, x2, y2 = sonuc.boxes.xyxy[i].cpu().numpy().tolist()
    return x1, y1, x2, y2, float(sonuc.boxes.conf[i])


def hedef_bul(model, kare, son_merkez=None, yakin=True):
    """Donus: (x1, y1, x2, y2, guven, asama)  ya da  None"""
    H, W = kare.shape[:2]
    s = _yolo_calistir(model, kare)
    if s is not None:
        return (*s, "YOLO")
    if not yakin:
        return None

    kw, kh = int(W * YAKIN_KIRPMA), int(H * YAKIN_KIRPMA)
    mx, my = son_merkez if son_merkez is not None else (W / 2, H / 2)
    x0 = int(np.clip(mx - kw / 2, 0, W - kw))
    y0 = int(np.clip(my - kh / 2, 0, H - kh))
    s = _yolo_calistir(model, kare[y0:y0 + kh, x0:x0 + kw])
    if s is None:
        return None
    x1, y1, x2, y2, g = s
    return x1 + x0, y1 + y0, x2 + x0, y2 + y0, g, "YOLO-ZOOM"


# ---------------------------------------------------------------------------
# Kamera
# ---------------------------------------------------------------------------
def kamera_kaynagi():
    if len(sys.argv) > 1:
        return int(sys.argv[1])
    adaylar = sorted(glob.glob("/dev/v4l/by-id/*BRIO*video-index0")) or \
              sorted(glob.glob("/dev/v4l/by-id/*Logitech*video-index0"))
    return os.path.realpath(adaylar[0]) if adaylar else 0


def kamera_ac():
    kaynak = kamera_kaynagi()
    cap = cv2.VideoCapture(kaynak, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, GENISLIK)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, YUKSEKLIK)
    cap.set(cv2.CAP_PROP_FPS, HEDEF_FPS)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.read()
    cap.set(cv2.CAP_PROP_FOCUS, ODAK)
    if not cap.isOpened():
        sys.exit(f"Kamera acilamadi ({kaynak}).")
    print(f"Kamera ({kaynak}): {int(cap.get(3))}x{int(cap.get(4))} @ {cap.get(5):.0f}fps"
          f" | cihaz={'GPU' if CIHAZ == 0 else 'CPU'}")
    return cap


# ---------------------------------------------------------------------------
# Ana dongu
# ---------------------------------------------------------------------------
def main():
    model = YOLO(MODEL_YOLU)
    cap = kamera_ac()

    yakin = YAKIN_TARAMA
    hata_kaydi = HATA_KAYDI
    if hata_kaydi:
        os.makedirs("hatalar", exist_ok=True)
    son_hata = 0.0
    son_merkez, yumusak, kayip = None, None, 0
    fps, onceki = 0.0, time.time()

    while True:
        ok, kare = cap.read()
        if not ok:
            print("Kare alinamadi")
            break
        H, W = kare.shape[:2]
        k = max(1.0, W / 1280.0)
        kalin = max(2, int(2 * k))

        sonuc = hedef_bul(model, kare, son_merkez, yakin)

        if sonuc is None:
            kayip += 1
            if kayip > 5:
                yumusak = None
            if kayip > 60:                  # ~2 sn yoksa ortadan aramaya don
                son_merkez = None
            if hata_kaydi and time.time() - son_hata > 1.0:
                cv2.imwrite(f"hatalar/bulunamadi_{int(time.time() * 1000)}.jpg", kare,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                son_hata = time.time()
            cv2.putText(kare, "HEDEF YOK", (int(20 * k), int(45 * k)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85 * k, (0, 0, 255), kalin)
        else:
            x1, y1, x2, y2, guven, asama = sonuc
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            r = max(x2 - x1, y2 - y1) / 2
            kayip = 0

            # Yumusatma (ani sicramada sifirla)
            if yumusak is None or np.hypot(cx - yumusak[0], cy - yumusak[1]) > max(30, 2 * r):
                yumusak = (cx, cy)
            else:
                yumusak = (YUMUSATMA * cx + (1 - YUMUSATMA) * yumusak[0],
                           YUMUSATMA * cy + (1 - YUMUSATMA) * yumusak[1])
            cx, cy = yumusak
            son_merkez = (cx, cy)

            hx, hy = cx - W / 2, cy - H / 2      # nisan noktasi simdilik ekran ortasi
            hazir = np.hypot(hx, hy) <= ATIS_TOLERANS_PX
            renk = (0, 255, 255) if hazir else (0, 255, 0)
            durum = "ATIS HAZIR" if hazir else "KILIT"

            cv2.rectangle(kare, (int(x1), int(y1)), (int(x2), int(y2)), renk, kalin)
            cv2.drawMarker(kare, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS,
                           int(20 * k), kalin)
            yazi = (f"{durum} [{asama} g={guven:.2f}]  merkez=({cx:.1f},{cy:.1f})"
                    f"  r={r:.1f}px  hata=({hx:+.0f},{hy:+.0f})")
            cv2.putText(kare, yazi, (int(20 * k), int(45 * k)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85 * k, renk, kalin)

        # Nisan noktasi + FPS
        cv2.drawMarker(kare, (W // 2, H // 2), (255, 255, 0), cv2.MARKER_TILTED_CROSS,
                       int(24 * k), kalin)
        simdi = time.time()
        fps = 0.9 * fps + 0.1 / max(simdi - onceki, 1e-6)
        onceki = simdi
        bilgi = f"FPS {fps:.0f} ({W}x{H})  zoom={'ACIK' if yakin else 'KAPALI'}" \
                f"  hata_kaydi={'ACIK' if hata_kaydi else 'KAPALI'}"
        cv2.putText(kare, bilgi, (int(20 * k), H - int(25 * k)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8 * k, (255, 255, 255), kalin)

        ow = min(W, ONIZLEME_W)
        cv2.imshow("YOLO Hedef", cv2.resize(kare, (ow, int(H * ow / W))))

        tus = cv2.waitKey(1) & 0xFF
        if tus == 27:
            break
        elif tus == ord("s"):
            ad = f"kayit_{int(time.time())}.png"
            cv2.imwrite(ad, kare)
            print(ad, "kaydedildi")
        elif tus == ord("h"):
            hata_kaydi = not hata_kaydi
            if hata_kaydi:
                os.makedirs("hatalar", exist_ok=True)
        elif tus == ord("z"):
            yakin = not yakin

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
