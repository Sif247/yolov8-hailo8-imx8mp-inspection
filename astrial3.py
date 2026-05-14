# -*- coding: utf-8 -*-
"""
astrial3.py — Sistema di Visione per Vassoi Batterie (Punto di Ingresso Principale)
======================================================================================
Applicazione di rilevamento oggetti in tempo reale per l'ispezione di vassoi batterie.
Esegue un modello YOLOv8 sull'NPU Hailo-8 montata su un SoC NXP i.MX8M Plus.

Panoramica del sistema
-----------------------
                  ┌─────────────┐
  Camera (V4L2)   │  GStreamer  │  frame BGR
  ───────────────►   pipeline   ├──────────────────────────┐
                  │  cattura    │                          │
                  └─────────────┘                          ▼
                                                  ┌─────────────────┐
                                                  │  Letterbox      │
                                                  │  (ridimensiona  │
                                                  │   preservando   │
                                                  │   il rapporto   │
                                                  │   d'aspetto)    │
                                                  └───────┬─────────┘
                                                          │ RGB float32
                                                          ▼
                                                  ┌─────────────────┐
                                                  │  Hailo-8 NPU    │
                                                  │  inferenza      │
                                                  │  YOLOv8         │
                                                  └───────┬─────────┘
                                                          │ tensori DFL
                                                          ▼
                                                  ┌─────────────────┐
                                                  │  Decodifica DFL │
                                                  │  + NMS          │
                                                  └───────┬─────────┘
                                                          │ rilevamenti
                  ┌──────────┐   ┌──────────┐             ▼
                  │  Allarme │   │  Rileva- │   ┌─────────────────┐
                  │  cicalino│◄──│  mento   │◄──│  Filtro di      │
                  │  (GPIO)  │   │ movimento│   │  contenimento   │
                  └──────────┘   └──────────┘   │  vassoio/slot   │
                                                └───────┬─────────┘
                                                        │
                                                        ▼
                                                  ┌─────────────────┐
                                                  │  HUD + display  │
                                                  │  / stream UDP   │
                                                  └─────────────────┘

Classi rilevate
----------------
  0 = holes    (slot vuoti del vassoio)
  1 = battery  (slot occupati da batterie)
  2 = tray     (il vassoio portante)

Sotto-moduli
------------
  config.py     — Tutte le soglie, i flag e le costanti hardware.
  buzzer.py     — Driver cicalino GPIO (libgpiod / gpioset).
  pipelines.py  — Costruttori di stringa pipeline GStreamer.
  detection.py  — Decoder DFL YOLOv8, NMS, utilità geometriche, segmentazione vassoio.
  display.py    — Rendering HUD e overlay su schermo.

Utilizzo
--------
  python astrial3.py [opzioni]

  Opzioni principali:
    --hef               Percorso del file modello HEF compilato (default: modello_finale.hef)
    --camera-index      Indice dispositivo V4L2 (default: 3)
    --headless          Esegui senza output video su schermo
    --stream-host IP    Abilita stream UDP H.264/MJPEG verso un host remoto
    --alarm-off         Disabilita l'allarme per oggetti estranei
    --buzzer-off        Disabilita il cicalino GPIO
    --windowed          Usa finestra normale invece di schermo intero

  Esegui `python astrial3.py --help` per la lista completa delle opzioni.
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import time

# ---------------------------------------------------------------------------
# Workaround font Qt per le build OpenCV in ambienti virtuali.
# Alcune build Yocto includono OpenCV linkato con Qt ma senza la directory
# dei font; impostare QT_QPA_FONTDIR evita un avviso rumoroso (non fatale).
# ---------------------------------------------------------------------------
if "QT_QPA_FONTDIR" not in os.environ:
    for _font_dir in (
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/truetype",
        "/usr/share/fonts",
    ):
        if os.path.isdir(_font_dir):
            os.environ["QT_QPA_FONTDIR"] = _font_dir
            break

import cv2
import numpy as np

# psutil è opzionale: se non installato, il monitoraggio CPU viene disabilitato.
try:
    import psutil
except ImportError:
    psutil = None

# ---------------------------------------------------------------------------
# Importazioni dai sotto-moduli del progetto
# ---------------------------------------------------------------------------
from config import (
    # Definizioni delle classi
    CLASS_COLORS, CLASS_NAMES,
    # Soglie di confidenza per classe
    MIN_CONF_BATTERY, MIN_CONF_DECODE, MIN_CONF_HOLES, MIN_CONF_TRAY, MIN_CONF_UNKNOWN,
    # Filtri geometrici per buchi/slot
    HOLE_EDGE_MARGIN_RATIO, MAX_OCCUPIED_SLOTS, MIN_HOLE_EDGE_MARGIN_PX, MIN_HOLE_SIZE_PX,
    # Flag di funzionalità
    FORCE_FULLSCREEN, SHOW_DASHBOARD_HUD, SHOW_STATS_OVERLAY,
    USE_GST_DEFAULT, USE_OPENCV_TRAY_SEGMENTATION,
    # Parametri del sistema di allarme
    ALARM_COMMAND, ALARM_CONSEC_FRAMES, ALARM_COOLDOWN_SECONDS,
    ALARM_DASHBOARD_ENABLED, ALARM_FOREIGN_ENABLED, ALARM_HOLD_SECONDS,
    ALARM_SNAPSHOT_DIR, ALARM_UNKNOWN_OVERLAP_IOU_SUPPRESS,
    # GPIO cicalino
    BUZZER_ACTIVE_HIGH, BUZZER_ENABLED, BUZZER_GPIO_CHIP, BUZZER_GPIO_LINE,
    # Rilevatore di intrusione da movimento
    INTRUSION_AUTO_RESET_AFTER_SECONDS, INTRUSION_LOCK_CLEAR_REQUIRED_FRAMES,
    INTRUSION_MOTION_ALARM_MIN_STREAK, INTRUSION_MOTION_BG_ALPHA,
    INTRUSION_MOTION_BG_ALPHA_INTRUSION, INTRUSION_MOTION_BG_ALPHA_INTRUSION_FAST,
    INTRUSION_MOTION_BG_ALPHA_PENDING, INTRUSION_MOTION_BG_ALPHA_PENDING_FAST,
    INTRUSION_MOTION_BLOB_MIN_AREA_RATIO, INTRUSION_MOTION_DIFF_THRESHOLD,
    INTRUSION_MOTION_EDGE_BLOB_KEEP_RATIO, INTRUSION_MOTION_EDGE_GUARD_PX,
    INTRUSION_MOTION_ENABLED, INTRUSION_MOTION_INTRUSION_STREAK_FOR_FAST_BG,
    INTRUSION_MOTION_LARGE_BLOB_RATIO, INTRUSION_MOTION_LUMA_JUMP,
    INTRUSION_MOTION_MIN_RATIO, INTRUSION_MOTION_PENDING_MIN_BLOB_RATIO,
    INTRUSION_MOTION_PENDING_RATIO, INTRUSION_MOTION_PENDING_STREAK_FOR_FAST_BG,
    INTRUSION_MOTION_ROI_H, INTRUSION_MOTION_ROI_W,
    INTRUSION_MOTION_STABLE_REQUIRED_FRAMES, INTRUSION_MOTION_STABLE_TRAY_IOU,
    INTRUSION_MOTION_WARMUP_FRAMES, INTRUSION_STARTUP_GRACE_SECONDS,
    # Tavolozza colori interfaccia
    UI_ALERT,
)
from buzzer import GpioBuzzer
from pipelines import (
    build_default_gst_pipeline, build_fallback_gst_pipeline,
    build_udp_stream_pipeline_h264, build_udp_stream_pipeline_mjpeg,
    build_wayland_output_pipeline,
)
from detection import (
    LetterboxInfo, box_inside_boxes_with_margin, box_inside_polygon_with_margin,
    compute_iou, decode_outputs, detect_tray_opencv,
    filter_min_center_distance, filter_overlapping,
    letterbox, point_in_boxes, point_in_tray_region,
)
from display import (
    draw_alarm_banner, draw_alarm_dashboard, draw_alert_frame_border,
    draw_compact_stats, draw_hud, draw_styled_box,
)


# ---------------------------------------------------------------------------
# Caricamento del modulo Hailo (import differito)
# ---------------------------------------------------------------------------

def load_hailo_module():
    """Importa il modulo ``hailo_platform`` a runtime.

    L'SDK Hailo non è disponibile sugli host di sviluppo, quindi l'import
    è differito e viene mostrato un messaggio chiaro se il modulo manca.

    Returns:
        Il modulo ``hailo_platform``.

    Raises:
        SystemExit: Se ``hailo_platform`` non è installato.
    """
    try:
        return importlib.import_module("hailo_platform")
    except ImportError as exc:
        # Messaggio di errore dettagliato: l'utente capisce subito il problema.
        raise SystemExit(
            "Modulo hailo_platform non trovato.\n"
            "Installa l'SDK Hailo e assicurati che l'ambiente virtuale "
            "includa il pacchetto hailo_platform."
        ) from exc


def parse_shape(shape) -> tuple[int, int, int]:
    """Converte una shape Hailo in una tupla ``(altezza, larghezza, canali)``.

    Hailo può restituire shape come ``(1, H, W, C)`` (batch incluso)
    oppure ``(H, W, C)`` (senza batch). Questa funzione normalizza entrambi
    i casi in una tripla consistente.

    Args:
        shape: Iterabile di dimensioni del tensore.

    Returns:
        Tupla ``(H, W, C)``.

    Raises:
        ValueError: Se la shape non può essere interpretata come tensore 3D.
    """
    dims = tuple(int(d) for d in shape)
    # Rimuovi la dimensione batch = 1 se presente (formato Hailo con batch).
    if len(dims) == 4 and dims[0] == 1:
        dims = dims[1:]
    if len(dims) != 3:
        raise ValueError(f"Shape del tensore non supportata: {shape}")
    return dims


# ---------------------------------------------------------------------------
# Applicazione principale
# ---------------------------------------------------------------------------

def main() -> None:
    """Analizza gli argomenti, inizializza l'hardware e avvia il loop principale."""

    # -----------------------------------------------------------------------
    # Parsing degli argomenti da riga di comando
    # -----------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Astrial3 — Sistema di visione per vassoi batterie su Hailo NPU",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Modello e hardware ---
    parser.add_argument("--hef", default="modello_finale.hef",
                        help="Percorso del file modello HEF compilato per Hailo")
    parser.add_argument("--camera-index", type=int, default=3,
                        help="Indice del dispositivo V4L2 (es. 3 → /dev/video3)")
    parser.add_argument("--camera-width",  type=int, default=1280,
                        help="Larghezza di acquisizione dalla camera in pixel")
    parser.add_argument("--camera-height", type=int, default=720,
                        help="Altezza di acquisizione dalla camera in pixel")
    parser.add_argument("--device-id", action="append", dest="device_ids",
                        help="ID dispositivo Hailo; ripetere per più NPU")

    # --- Acquisizione GStreamer ---
    parser.add_argument("--gst-pipeline", default="",
                        help="Stringa pipeline GStreamer completa (sovrascrive --gst-default)")
    parser.add_argument("--gst-default", action="store_true", default=USE_GST_DEFAULT,
                        help="Usa la pipeline GStreamer con accelerazione hardware G2D")

    # --- Inferenza NPU ---
    parser.add_argument("--input-scale", type=float, default=255.0,
                        help="Divisore per normalizzare i pixel prima dell'inferenza (es. 255)")
    parser.add_argument("--confidence",  type=float, default=MIN_CONF_DECODE,
                        help="Soglia di confidenza globale passata al decoder DFL")
    parser.add_argument("--iou",         type=float, default=0.60,
                        help="Soglia IoU per la soppressione non-massima (NMS)")
    parser.add_argument("--min-area",    type=float, default=20.0,
                        help="Area minima del bounding box (px²) per mantenere una detection")
    parser.add_argument("--min-center-dist", type=float, default=0.0,
                        help="Distanza minima in pixel tra centri di detection diverse (0 = disabilitato)")
    parser.add_argument("--max-overlap", type=float, default=0.1,
                        help="IoU massimo tollerato tra due detection (cross-classe); 0.0 = nessun contatto, 1.0 = disabilitato")
    parser.add_argument("--max-dets",    type=int,   default=120,
                        help="Numero massimo di rilevamenti per frame")
    parser.add_argument("--decode-topk", type=int,   default=350,
                        help="Pre-filtra i top-K anchor DFL prima dell'NMS (0 = disabilitato)")
    parser.add_argument("--point-box-size", type=float, default=28.0,
                        help="Dimensione box sintetico per modelli con output a punto")
    parser.add_argument("--infer-every", type=int, default=10,
                        help="Esegui l'inferenza NPU ogni N frame; riusa le detection nel frattempo")

    # --- Display e visualizzazione ---
    parser.add_argument("--headless", action="store_true",
                        help="Disabilita tutto l'output video; salva snapshot in /tmp")
    parser.add_argument("--headless-save-every", type=int, default=30,
                        help="In modalità headless, salva un JPEG ogni N frame")
    parser.add_argument("--show-every",  type=int,   default=3,
                        help="Aggiorna il preview ogni N frame (riduce il carico CPU della UI)")
    parser.add_argument("--show-scale",  type=float, default=0.75,
                        help="Fattore di scala della finestra di preview (1.0 = risoluzione piena)")
    parser.add_argument("--stats-overlay-off", action="store_true",
                        help="Nasconde l'overlay compatto con FPS e tempo di inferenza")
    parser.add_argument("--fullscreen",  action="store_true", default=FORCE_FULLSCREEN,
                        help="Apre la finestra in modalità schermo intero")
    parser.add_argument("--windowed",    action="store_true",
                        help="Forza la finestra in modalità normale (non schermo intero)")
    parser.add_argument("--wayland",     action="store_true", default=True,
                        help="Usa waylandsink per l'output video (default attivo)")
    parser.add_argument("--no-wayland",  dest="wayland", action="store_false",
                        help="Usa cv2.imshow invece di waylandsink")

    # --- Streaming UDP ---
    parser.add_argument("--stream-host", default="192.168.137.1",
                        help="IP di destinazione per lo stream UDP (es. 192.168.1.50)")
    parser.add_argument("--stream-port", type=int, default=5000,
                        help="Porta UDP di destinazione per lo stream")

    # --- Sistema di allarme ---
    parser.add_argument("--alarm-off", action="store_true",
                        help="Disabilita completamente l'allarme oggetti estranei")
    parser.add_argument("--alarm-consecutive-frames", type=int,
                        default=int(ALARM_CONSEC_FRAMES),
                        help="Frame consecutivi con intrusione necessari per scattare l'allarme")
    parser.add_argument("--alarm-hold-seconds",     type=float, default=ALARM_HOLD_SECONDS,
                        help="Durata in secondi del banner di allarme dopo il trigger")
    parser.add_argument("--alarm-cooldown-seconds", type=float, default=ALARM_COOLDOWN_SECONDS,
                        help="Intervallo minimo tra due allarmi consecutivi")
    parser.add_argument("--alarm-snapshot-dir",     default=ALARM_SNAPSHOT_DIR,
                        help="Directory dove salvare gli snapshot JPEG degli allarmi")
    parser.add_argument("--alarm-dashboard-off",    action="store_true",
                        help="Nasconde il pannello dashboard di allarme a schermo")
    parser.add_argument("--alarm-command", default=ALARM_COMMAND,
                        help="Comando shell eseguito all'allarme. Segnaposto: {ts} {frame} {count}")

    # --- Rilevatore di intrusione da movimento ---
    parser.add_argument("--intrusion-motion-off", action="store_true",
                        help="Disabilita il rilevatore di movimento (sottrazione di sfondo)")
    parser.add_argument("--intrusion-motion-min-ratio",     type=float,
                        default=INTRUSION_MOTION_MIN_RATIO,
                        help="Rapporto minimo pixel in movimento per triggerare l'intrusione")
    parser.add_argument("--intrusion-motion-pending-ratio", type=float,
                        default=INTRUSION_MOTION_PENDING_RATIO,
                        help="Rapporto pixel per entrare nello stato 'pending' (pre-allarme)")
    parser.add_argument("--intrusion-lock-clear-frames",    type=int,
                        default=INTRUSION_LOCK_CLEAR_REQUIRED_FRAMES,
                        help="Frame puliti necessari per sbloccare il modello di sfondo")
    parser.add_argument("--intrusion-auto-reset-after-seconds", type=float,
                        default=INTRUSION_AUTO_RESET_AFTER_SECONDS,
                        help="Reset automatico sfondo se l'intrusione persiste oltre questo tempo")

    # --- Cicalino GPIO ---
    parser.add_argument("--buzzer-off",         action="store_true",
                        help="Disabilita il cicalino GPIO")
    parser.add_argument("--buzzer-gpio-chip",   default=BUZZER_GPIO_CHIP,
                        help="Nome del chip GPIO per il cicalino (es. gpiochip1)")
    parser.add_argument("--buzzer-gpio-line",   type=int, default=BUZZER_GPIO_LINE,
                        help="Numero della linea GPIO sul chip selezionato")
    parser.add_argument("--buzzer-active-low",  action="store_true",
                        help="Usa logica active-low per il pin del cicalino")
    parser.add_argument("--buzzer-self-test",   action="store_true",
                        help="Emette un beep di test all'avvio per verificare il cablaggio")

    args = parser.parse_args()

    # Sanificazione degli argomenti numerici: valori negativi o zero non ammessi.
    if args.windowed:
        args.fullscreen = False
    args.infer_every  = max(1, int(args.infer_every))
    args.show_every   = max(1, int(args.show_every))
    args.decode_topk  = max(0, int(args.decode_topk))
    args.show_scale   = max(0.1, float(args.show_scale))

    # Flag derivati dagli argomenti e dalla configurazione globale.
    show_stats_overlay       = SHOW_STATS_OVERLAY and not args.stats_overlay_off
    alarm_enabled            = ALARM_FOREIGN_ENABLED and not args.alarm_off
    alarm_dashboard_enabled  = ALARM_DASHBOARD_ENABLED and not args.alarm_dashboard_off
    intrusion_motion_enabled = INTRUSION_MOTION_ENABLED and not args.intrusion_motion_off

    # -----------------------------------------------------------------------
    # Verifica dell'esistenza del file modello HEF
    # -----------------------------------------------------------------------
    if not os.path.exists(args.hef):
        raise SystemExit(f"File modello HEF non trovato: {args.hef}")

    # Import differito dell'SDK Hailo (non disponibile su PC di sviluppo).
    hailo = load_hailo_module()

    # -----------------------------------------------------------------------
    # Inizializzazione camera: pipeline G2D → fallback software → OpenCV
    # -----------------------------------------------------------------------
    # Gerarchia di tentativi:
    #  1. Pipeline GStreamer passata via --gst-pipeline (priorità massima)
    #  2. Pipeline hardware G2D (imxvideoconvert_g2d) se --gst-default
    #  3. Pipeline software videoconvert (fallback GStreamer)
    #  4. cv2.VideoCapture classico (fallback universale)
    gst_pipeline = args.gst_pipeline.strip()
    if not gst_pipeline and args.gst_default:
        # Costruisce la pipeline hardware ottimizzata per i.MX8MP.
        gst_pipeline = build_default_gst_pipeline(
            args.camera_index, args.camera_width, args.camera_height
        )

    cap = None
    if gst_pipeline:
        cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            print("[*] Backend camera: GStreamer imxvideoconvert_g2d")
            print(f"[*] Pipeline GStreamer: {gst_pipeline}")
        else:
            cap.release()
            cap = None
            if args.gst_default and not args.gst_pipeline.strip():
                # Prova il fallback software alle risoluzioni supportate.
                for fallback_w, fallback_h in [
                    (args.camera_width, args.camera_height),
                    (1280, 720),  # risoluzione standard di sicurezza
                ]:
                    fb_pipeline = build_fallback_gst_pipeline(
                        args.camera_index, fallback_w, fallback_h
                    )
                    cap = cv2.VideoCapture(fb_pipeline, cv2.CAP_GSTREAMER)
                    if cap.isOpened():
                        print("[*] Backend camera: GStreamer videoconvert (fallback software)")
                        print(f"[*] Pipeline GStreamer: {fb_pipeline}")
                        break
                    cap.release()
                    cap = None
            if cap is None:
                print("[!] GStreamer non disponibile — uso cv2.VideoCapture(index) come fallback")

    if cap is None:
        # Ultimo tentativo: acquisizione diretta OpenCV senza GStreamer.
        cap = cv2.VideoCapture(args.camera_index)
        if not cap.isOpened():
            raise SystemExit(f"Impossibile aprire la camera VideoCapture({args.camera_index})")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
        # Buffer size = 1: sempre il frame più recente, nessun frame in coda.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"[*] Backend camera: OpenCV VideoCapture({args.camera_index})")

    # -----------------------------------------------------------------------
    # Inizializzazione cicalino GPIO
    # -----------------------------------------------------------------------
    buzzer: GpioBuzzer | None = None
    buzzer_enabled = BUZZER_ENABLED and not args.buzzer_off
    if buzzer_enabled:
        if shutil.which("gpioset") is None:
            # gpioset non trovato nel PATH: libgpiod-tools non è installato.
            print("[WARN] gpioset non trovato — cicalino disabilitato (installa libgpiod-tools)")
        else:
            try:
                buzzer = GpioBuzzer(
                    chip=args.buzzer_gpio_chip,
                    line=args.buzzer_gpio_line,
                    active_high=not args.buzzer_active_low,
                )
                polarity = "active-low" if args.buzzer_active_low else "active-high"
                print(f"[*] Cicalino su {args.buzzer_gpio_chip} linea {args.buzzer_gpio_line} ({polarity})")
                if args.buzzer_self_test:
                    # Test di verifica cablaggio: emette un beep breve di 200ms.
                    buzzer.pulse(0.20)
                    print("[*] Self-test cicalino OK")
            except (OSError, ValueError) as exc:
                print(f"[WARN] Inizializzazione cicalino fallita: {exc}")
                print("[WARN] Verificare pinmux (I2C→GPIO), permessi GPIO e mapping chip/linea")
                buzzer = None

    # -----------------------------------------------------------------------
    # Caricamento del modello HEF su Hailo VDevice
    # -----------------------------------------------------------------------
    print(f"[*] Caricamento HEF: {args.hef}")
    hef = hailo.HEF(args.hef)
    # Leggi la shape del tensore di ingresso per impostare la risoluzione letterbox.
    input_info = hef.get_input_vstream_infos()[0]
    input_h, input_w, _ = parse_shape(input_info.shape)

    # Crea i parametri del VDevice; se specificati, usa gli ID dispositivo.
    params = hailo.VDevice.create_params()
    if args.device_ids:
        params.device_ids = args.device_ids

    # -----------------------------------------------------------------------
    # Inizializzazione output video: Wayland o fallback cv2.imshow
    # -----------------------------------------------------------------------
    video_writer: cv2.VideoWriter | None = None
    window_name = "Astrial3 — Battery Tray Vision"

    if not args.headless and args.wayland:
        # Tenta di aprire un VideoWriter verso waylandsink.
        wl_pipeline = build_wayland_output_pipeline(args.camera_width, args.camera_height)
        wl_writer = cv2.VideoWriter(
            wl_pipeline, cv2.CAP_GSTREAMER, 0, 30,
            (args.camera_width, args.camera_height), True,
        )
        if wl_writer.isOpened():
            video_writer = wl_writer
            print("[*] Backend display: waylandsink (GStreamer)")
        else:
            wl_writer.release()
            print("[!] waylandsink non disponibile — fallback su cv2.imshow")

    # -----------------------------------------------------------------------
    # Inizializzazione streaming UDP (H.264 hardware → MJPEG software)
    # -----------------------------------------------------------------------
    udp_writer: cv2.VideoWriter | None = None
    udp_codec = "none"
    if args.stream_host.strip():
        udp_sz = (args.camera_width, args.camera_height)
        # Prova prima l'encoder H.264 VPU, poi il fallback MJPEG software.
        for codec, build_fn in [
            ("H264/imxh264enc", build_udp_stream_pipeline_h264),
            ("MJPEG/jpegenc",   build_udp_stream_pipeline_mjpeg),
        ]:
            udp_pipeline = build_fn(args.stream_host, args.stream_port, *udp_sz)
            udp_w = cv2.VideoWriter(udp_pipeline, cv2.CAP_GSTREAMER, 0, 30, udp_sz, True)
            if udp_w.isOpened():
                udp_writer = udp_w
                udp_codec = codec
                print(f"[*] Stream UDP → {args.stream_host}:{args.stream_port} ({codec})")
                break
            udp_w.release()
        if udp_writer is None:
            print("[!] Stream UDP non avviato (imxh264enc e jpegenc non disponibili)")

    # -----------------------------------------------------------------------
    # Variabili di stato del loop principale
    # -----------------------------------------------------------------------
    frame_counter       = 0      # Contatore frame totali dall'avvio
    fps_count           = 0      # Frame contati nell'intervallo FPS corrente
    fps_t0              = time.time()  # Timestamp inizio intervallo FPS
    fps                 = 0.0          # FPS calcolati nell'ultimo secondo
    cpu_usage           = -1.0   # -1 = non disponibile (psutil assente)
    npu_usage           = 0.0    # % utilizzo NPU (media mobile esponenziale)
    last_infer_ms       = 0.0    # Ultimo tempo di inferenza in ms
    # Lista detections: ogni elemento è (x1, y1, x2, y2, score, cls_id)
    last_detections: list[tuple[float, float, float, float, float, int]] = []
    loop_t_prev         = time.perf_counter()  # Timestamp inizio frame precedente
    loop_start_ts       = time.time()           # Timestamp avvio applicazione (per grace period)

    # --- Stato del sistema di allarme ---
    alarm_consecutive_hits = 0    # Frame consecutivi con intrusione rilevata
    alarm_last_trigger_ts  = 0.0  # Timestamp dell'ultimo allarme scattato
    alarm_banner_until     = 0.0  # Timestamp fino a cui mostrare il banner
    alarm_last_reason      = "idle"  # Ultima motivazione dell'allarme
    alarm_trigger_count    = 0    # Numero totale di allarmi scattati

    # --- Stato del rilevatore di intrusione da movimento ---
    tray_bg_model: np.ndarray | None = None  # Modello di sfondo (media mobile float32)
    tray_bg_warmup_frames  = 0   # Frame di riscaldamento accumulati per il BG model
    motion_pending_streak  = 0   # Frame consecutivi in stato "pending" (pre-intrusione)
    motion_intrusion_streak = 0  # Frame consecutivi con intrusione confermata
    intrusion_bg_lock_active = False  # True: sfondo bloccato durante allarme attivo
    intrusion_clear_streak   = 0     # Frame puliti consecutivi per sbloccare il BG
    intrusion_persist_start_ts = 0.0 # Timestamp inizio intrusione persistente (auto-reset)
    last_tray_box: tuple[int, int, int, int] | None = None  # Box vassoio del frame precedente
    stable_tray_frames = 0  # Frame consecutivi con vassoio stabile (IoU ≥ soglia)

    try:
        # Crea la finestra OpenCV solo se non si usa Wayland e non è headless.
        if not args.headless and video_writer is None:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            if args.fullscreen:
                cv2.setWindowProperty(
                    window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                )

        # Apre il VDevice Hailo come context manager: gestisce la cleanup automatica.
        with hailo.VDevice(params) as vdevice:
            # Carica la rete nel VDevice e ottieni il network group.
            network_group = vdevice.configure(hef)
            if isinstance(network_group, (list, tuple)):
                network_group = network_group[0]

            # Crea i parametri dei vstream in/out:
            # quantized=False + FLOAT32 → riceve output come float non quantizzati.
            in_params = hailo.InputVStreamParams.make_from_network_group(
                network_group, quantized=False, format_type=hailo.FormatType.FLOAT32
            )
            out_params = hailo.OutputVStreamParams.make_from_network_group(
                network_group, quantized=False, format_type=hailo.FormatType.FLOAT32
            )

            print(f"[+] Pronto. Shape ingresso: {input_h}×{input_w}")
            print("[*] Mapping classi: 0=holes  1=battery  2=tray")

            # Attiva il network group (alloca risorse NPU) e crea la pipeline di inferenza.
            with network_group.activate(network_group.create_params()):
                with hailo.InferVStreams(network_group, in_params, out_params) as pipeline:

                    # --- Variabili di stato del rilevatore movimento (aggiornate ogni frame) ---
                    motion_intrusion = False   # True se intrusione da movimento confermata
                    motion_pending   = False   # True se in stato pre-allarme (movimento parziale)
                    motion_ratio     = 0.0     # Rapporto pixel in movimento / totale ROI
                    largest_blob_ratio = 0.0   # Rapporto area blob più grande / totale ROI
                    motion_intrusion_boxes: list[tuple[int, int, int, int]] = []  # Box blob rilevati

                    # ===============================================================
                    # LOOP PRINCIPALE DI ELABORAZIONE FRAME
                    # ===============================================================
                    while True:

                        # -----------------------------------------------------------
                        # Timing: misura il tempo trascorso dall'ultimo frame
                        # -----------------------------------------------------------
                        loop_t_now = time.perf_counter()
                        frame_ms   = max(1.0, (loop_t_now - loop_t_prev) * 1000.0)
                        loop_t_prev = loop_t_now

                        # Aggiorna l'utilizzo CPU ogni 10 frame (campionamento asincrono).
                        if psutil is not None and (frame_counter % 10 == 0):
                            cpu_usage = psutil.cpu_percent(interval=None)

                        # -----------------------------------------------------------
                        # CATTURA FRAME dalla camera
                        # -----------------------------------------------------------
                        t_read = time.perf_counter()
                        ok, frame = cap.read()
                        read_ms = (time.perf_counter() - t_read) * 1000.0

                        # Salta frame non validi (camera lenta, buffer vuoto, ecc.).
                        if not ok or frame is None:
                            continue
                        # Verifica che il frame abbia almeno 3 canali (BGR).
                        if frame.ndim != 3 or frame.shape[2] < 3:
                            continue
                        # Rimuovi eventuale canale alfa (frame BGRA → BGR).
                        if frame.shape[2] > 3:
                            frame = frame[:, :, :3]

                        # overlay è il frame su cui disegniamo annotazioni e HUD.
                        overlay = frame

                        # -----------------------------------------------------------
                        # INFERENZA NPU (ogni N frame; riusa le detection nel frattempo)
                        # -----------------------------------------------------------
                        prep_ms = decode_ms = 0.0
                        run_inference = (frame_counter % args.infer_every) == 0

                        if run_inference:
                            # 1) Letterbox: ridimensiona il frame mantenendo il rapporto d'aspetto
                            #    e aggiunge padding grigio per raggiungere la shape del modello.
                            t_prep = time.perf_counter()
                            lb_img, lb = letterbox(frame, (input_w, input_h))
                            # 2) Converti BGR → RGB e normalizza a float32 nell'intervallo [0,1].
                            inp = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB).astype(np.float32)
                            if args.input_scale > 0:
                                inp /= args.input_scale
                            # 3) Aggiungi dimensione batch richiesta da Hailo: (H,W,C) → (1,H,W,C).
                            inp = np.expand_dims(inp, axis=0)
                            prep_ms = (time.perf_counter() - t_prep) * 1000.0

                            # 4) Esegui l'inferenza sull'NPU Hailo.
                            t_infer = time.perf_counter()
                            outputs = pipeline.infer({input_info.name: inp})
                            infer_ms = (time.perf_counter() - t_infer) * 1000.0
                            last_infer_ms = infer_ms

                            # Calcola utilizzo NPU come percentuale di tempo (media mobile α=0.20).
                            npu_instant = max(0.0, min(100.0, (infer_ms / frame_ms) * 100.0))
                            npu_usage   = 0.80 * npu_usage + 0.20 * npu_instant

                            # Al primo frame: stampa le shape dei tensori di output per debug.
                            if frame_counter == 0:
                                for out_key, out_val in outputs.items():
                                    arr = np.asarray(out_val)
                                    print(
                                        f"[DBG] {out_key}: shape={arr.shape} dtype={arr.dtype} "
                                        f"min={float(np.min(arr)):.4f} max={float(np.max(arr)):.4f}"
                                    )

                            # 5) Decodifica le uscite DFL del modello YOLOv8:
                            #    tensori regressione + classificazione → bounding box con score.
                            t_decode = time.perf_counter()
                            detections = decode_outputs(
                                outputs=outputs,
                                lb=lb,
                                input_size=(input_h, input_w),
                                frame_shape=frame.shape[:2],
                                conf_thr=args.confidence,
                                iou_thr=args.iou,
                                min_area=args.min_area,
                                max_dets=args.max_dets,
                                point_box_size=args.point_box_size,
                                decode_topk=args.decode_topk,
                            )
                            if args.min_center_dist > 0:
                                detections = filter_min_center_distance(detections, args.min_center_dist)
                            if args.max_overlap < 1.0:
                                detections = filter_overlapping(detections, args.max_overlap)
                            decode_ms = (time.perf_counter() - t_decode) * 1000.0
                            last_detections = detections
                        else:
                            # Nei frame intermedi riutilizza le detection precedenti.
                            infer_ms = last_infer_ms
                            # Decadimento esponenziale del NPU usage quando idle.
                            npu_usage *= 0.88
                            detections = last_detections

                        # -----------------------------------------------------------
                        # PASS 1 — Identificazione box vassoio e tracking stabilità
                        # -----------------------------------------------------------
                        t_pass1 = time.perf_counter()
                        tray_boxes: list[tuple[int, int, int, int]] = []
                        best_tray_box: tuple[int, int, int, int] | None = None
                        best_tray_score = -1.0

                        for x1, y1, x2, y2, score, cls_id in detections:
                            # Considera solo le detection di classe "tray" (cls_id=2)
                            # con confidenza sufficiente.
                            if cls_id != 2 or score < MIN_CONF_TRAY:
                                continue
                            x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
                            tray_boxes.append((x1i, y1i, x2i, y2i))
                            # Mantieni il vassoio con lo score più alto come "best".
                            if score > best_tray_score:
                                best_tray_score = score
                                best_tray_box   = (x1i, y1i, x2i, y2i)
                        pass1_ms = (time.perf_counter() - t_pass1) * 1000.0

                        # Calcola il margine dinamico per i buchi in base alla dimensione del vassoio.
                        # Margine più grande → i buchi ai bordi del vassoio vengono scartati.
                        hole_edge_margin_px = MIN_HOLE_EDGE_MARGIN_PX
                        if best_tray_box is not None:
                            tw = max(1, best_tray_box[2] - best_tray_box[0])
                            th = max(1, best_tray_box[3] - best_tray_box[1])
                            hole_edge_margin_px = max(
                                MIN_HOLE_EDGE_MARGIN_PX,
                                int(min(tw, th) * HOLE_EDGE_MARGIN_RATIO),
                            )

                        # Confronta il vassoio del frame corrente con quello del precedente via IoU.
                        # Se il vassoio si sposta, azzera il modello di sfondo del rilevatore.
                        if best_tray_box is not None and last_tray_box is not None:
                            iou_val = compute_iou(
                                np.array(last_tray_box, dtype=np.float32),
                                np.array(best_tray_box, dtype=np.float32),
                            )
                            if iou_val >= INTRUSION_MOTION_STABLE_TRAY_IOU:
                                # Vassoio stabile: incrementa il contatore di stabilità.
                                stable_tray_frames += 1
                            else:
                                # Il vassoio si è spostato: reset completo del modello di sfondo.
                                stable_tray_frames  = 0
                                tray_bg_model       = None
                                tray_bg_warmup_frames = 0
                                motion_pending_streak = 0
                                motion_intrusion_streak = 0
                        else:
                            stable_tray_frames = 0
                            if best_tray_box is None:
                                # Nessun vassoio rilevato: azzera le streak di movimento.
                                motion_pending_streak   = 0
                                motion_intrusion_streak = 0
                        last_tray_box = best_tray_box

                        # -----------------------------------------------------------
                        # RILEVATORE DI INTRUSIONE DA MOVIMENTO
                        # (sottrazione di sfondo tramite media mobile nella ROI del vassoio)
                        # -----------------------------------------------------------
                        t_motion = time.perf_counter()
                        # Esegui il rilevatore solo su 1 frame su 3 (risparmio CPU).
                        run_motion_this_frame = (frame_counter % 3) == 0
                        # Il rilevatore è attivo solo se: abilitato, vassoio stabile,
                        # grace period iniziale superato.
                        motion_detector_active = (
                            intrusion_motion_enabled
                            and best_tray_box is not None
                            and stable_tray_frames >= INTRUSION_MOTION_STABLE_REQUIRED_FRAMES
                            and (time.time() - loop_start_ts) >= INTRUSION_STARTUP_GRACE_SECONDS
                        )

                        if motion_detector_active and run_motion_this_frame:
                            # Reset degli output del rilevatore per questo frame.
                            motion_intrusion = motion_pending = False
                            motion_ratio = largest_blob_ratio = 0.0
                            motion_intrusion_boxes = []
                            tx1, ty1, tx2, ty2 = best_tray_box

                            # La ROI deve essere abbastanza grande per l'analisi.
                            if tx2 - tx1 > 12 and ty2 - ty1 > 12:
                                # Estrai la ROI del vassoio in scala di grigi.
                                gray      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                                tray_gray = gray[ty1:ty2, tx1:tx2]
                                # Ridimensiona a dimensione fissa per efficienza computazionale.
                                tray_gray = cv2.resize(
                                    tray_gray,
                                    (INTRUSION_MOTION_ROI_W, INTRUSION_MOTION_ROI_H),
                                    interpolation=cv2.INTER_LINEAR,
                                )

                                if tray_bg_model is None:
                                    # Primo frame utile: inizializza il modello di sfondo.
                                    tray_bg_model = tray_gray.astype(np.float32)
                                    tray_bg_warmup_frames = 0
                                else:
                                    # Converti il modello di sfondo float32 in uint8 per il confronto.
                                    bg_u8 = cv2.convertScaleAbs(tray_bg_model)
                                    # Calcola il salto globale di luminanza (cambio illuminazione).
                                    luma_jump = abs(
                                        float(np.mean(tray_gray)) - float(np.mean(bg_u8))
                                    )

                                    if luma_jump >= INTRUSION_MOTION_LUMA_JUMP:
                                        # Cambio illuminazione globale: adatta il BG rapidamente
                                        # senza triggerare l'allarme (luce accesa/spenta, ecc.).
                                        cv2.accumulateWeighted(tray_gray, tray_bg_model, 0.20)
                                        tray_bg_warmup_frames = min(
                                            tray_bg_warmup_frames + 1, INTRUSION_MOTION_WARMUP_FRAMES
                                        )
                                        motion_pending_streak   = 0
                                        motion_intrusion_streak = 0
                                    else:
                                        # Percorso normale: calcola la maschera foreground
                                        # come differenza assoluta tra frame corrente e sfondo.
                                        diff = cv2.absdiff(tray_gray, bg_u8)
                                        # Soglia per binarizzare: pixel sopra soglia = foreground.
                                        _, fg = cv2.threshold(
                                            diff, INTRUSION_MOTION_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY
                                        )
                                        # Pulizia morfologica: elimina rumore e riempie piccoli buchi.
                                        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,   np.ones((3, 3), np.uint8))
                                        fg = cv2.morphologyEx(fg, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8))
                                        fg = cv2.medianBlur(fg, 5)

                                        # Rapporto pixel foreground rispetto all'area totale ROI.
                                        motion_ratio = float(cv2.countNonZero(fg)) / float(fg.size)

                                        # Trova i contorni dei blob di foreground.
                                        contours, _ = cv2.findContours(
                                            fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                                        )
                                        # Area minima in pixel per considerare un blob rilevante.
                                        min_blob_area = (
                                            INTRUSION_MOTION_BLOB_MIN_AREA_RATIO
                                            * float(fg.shape[0] * fg.shape[1])
                                        )
                                        # Fattori di scala per riproiettare le coordinate ROI → frame.
                                        sx = (tx2 - tx1) / float(INTRUSION_MOTION_ROI_W)
                                        sy = (ty2 - ty1) / float(INTRUSION_MOTION_ROI_H)

                                        for cnt in contours:
                                            area = cv2.contourArea(cnt)
                                            if area < min_blob_area:
                                                continue  # Blob troppo piccolo: rumore, ignoralo.

                                            blob_ratio = area / float(fg.shape[0] * fg.shape[1])
                                            if blob_ratio > largest_blob_ratio:
                                                largest_blob_ratio = blob_ratio

                                            rx, ry, rw, rh = cv2.boundingRect(cnt)
                                            # I blob ai bordi della ROI possono essere artefatti
                                            # di jitter del vassoio: scarta quelli piccoli.
                                            touches_edge = (
                                                rx <= INTRUSION_MOTION_EDGE_GUARD_PX
                                                or ry <= INTRUSION_MOTION_EDGE_GUARD_PX
                                                or (rx + rw) >= (fg.shape[1] - INTRUSION_MOTION_EDGE_GUARD_PX)
                                                or (ry + rh) >= (fg.shape[0] - INTRUSION_MOTION_EDGE_GUARD_PX)
                                            )
                                            if touches_edge and blob_ratio < INTRUSION_MOTION_EDGE_BLOB_KEEP_RATIO:
                                                continue  # Artefatto di bordo: scarta.

                                            # Riproietta le coordinate del blob da spazio ROI
                                            # allo spazio del frame intero.
                                            motion_intrusion_boxes.append((
                                                tx1 + int(rx * sx),        ty1 + int(ry * sy),
                                                tx1 + int((rx + rw) * sx), ty1 + int((ry + rh) * sy),
                                            ))

                                        # Stato "pending": movimento parziale, non ancora allarme.
                                        motion_pending = (
                                            motion_ratio >= float(args.intrusion_motion_pending_ratio)
                                            and len(motion_intrusion_boxes) > 0
                                            and largest_blob_ratio >= INTRUSION_MOTION_PENDING_MIN_BLOB_RATIO
                                        )
                                        motion_pending_streak = (
                                            motion_pending_streak + 1 if motion_pending else 0
                                        )

                                        # Intrusione confermata: blob significativo dopo il riscaldamento.
                                        motion_intrusion = (
                                            tray_bg_warmup_frames >= INTRUSION_MOTION_WARMUP_FRAMES
                                            and (
                                                motion_ratio >= float(args.intrusion_motion_min_ratio)
                                                or largest_blob_ratio >= INTRUSION_MOTION_LARGE_BLOB_RATIO
                                            )
                                            and len(motion_intrusion_boxes) > 0
                                        )
                                        motion_intrusion_streak = (
                                            motion_intrusion_streak + 1 if motion_intrusion else 0
                                        )

                                        # Aggiorna il modello di sfondo con alpha variabile:
                                        # alpha più alto → aggiornamento più rapido (meno memoria).
                                        # Il BG è bloccato durante l'allarme attivo.
                                        if not intrusion_bg_lock_active:
                                            if motion_intrusion:
                                                # Durante l'intrusione: aggiornamento lento (oggetto fermo).
                                                bg_alpha = (
                                                    INTRUSION_MOTION_BG_ALPHA_INTRUSION_FAST
                                                    if motion_intrusion_streak >= INTRUSION_MOTION_INTRUSION_STREAK_FOR_FAST_BG
                                                    else INTRUSION_MOTION_BG_ALPHA_INTRUSION
                                                )
                                            elif motion_pending:
                                                # Stato pending: aggiornamento moderato.
                                                bg_alpha = (
                                                    INTRUSION_MOTION_BG_ALPHA_PENDING_FAST
                                                    if motion_pending_streak >= INTRUSION_MOTION_PENDING_STREAK_FOR_FAST_BG
                                                    else INTRUSION_MOTION_BG_ALPHA_PENDING
                                                )
                                            else:
                                                # Scena stabile: aggiornamento lento standard.
                                                bg_alpha = INTRUSION_MOTION_BG_ALPHA
                                            cv2.accumulateWeighted(tray_gray, tray_bg_model, bg_alpha)
                                            tray_bg_warmup_frames += 1

                        elif not motion_detector_active:
                            # Rilevatore non attivo: azzera tutti gli output di movimento.
                            motion_intrusion = motion_pending = False
                            motion_ratio = 0.0
                            motion_intrusion_boxes = []
                            motion_pending_streak = motion_intrusion_streak = 0

                        motion_ms = (time.perf_counter() - t_motion) * 1000.0

                        # -----------------------------------------------------------
                        # RAFFINAMENTO CONTORNO VASSOIO con OpenCV (opzionale)
                        # -----------------------------------------------------------
                        # Usa Canny + morfologia + convexHull per estrarre il poligono
                        # preciso del vassoio, sostituendo il box YOLO con un contorno reale.
                        t_opencv = time.perf_counter()
                        opencv_tray    = None
                        opencv_tray_i32 = None
                        if USE_OPENCV_TRAY_SEGMENTATION and best_tray_box is not None:
                            opencv_tray = detect_tray_opencv(frame, roi_box=best_tray_box)
                            if opencv_tray is not None:
                                # Visualizza il contorno del vassoio rilevato via OpenCV.
                                opencv_tray_i32 = opencv_tray.astype(np.int32)
                                cv2.drawContours(overlay, [opencv_tray_i32], 0, (255, 215, 0), 2)
                                cv2.putText(
                                    overlay, "tray_cv", tuple(opencv_tray[0]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 215, 0), 2,
                                )
                        opencv_ms = (time.perf_counter() - t_opencv) * 1000.0

                        # -----------------------------------------------------------
                        # PASS 2 — Gate di confidenza per classe + filtro di contenimento
                        # -----------------------------------------------------------
                        # Per ogni detection applicare:
                        #  a) soglia di confidenza per classe (battery > holes > unknown)
                        #  b) filtro dimensione minima per i buchi
                        #  c) contenimento nel vassoio (polygon o bbox)
                        t_pass2 = time.perf_counter()
                        counts           = {0: 0, 1: 0, 2: 0}
                        class_ids_seen: set[int] = set()
                        tray_items: list     = []   # Rilevamenti del vassoio
                        unknown_items: list  = []   # Classi sconosciute (non in CLASS_NAMES)
                        foreign_in_tray_items: list = []   # Oggetti estranei dentro il vassoio
                        occupied_candidates: list   = []   # Buchi + batterie candidati

                        for x1, y1, x2, y2, score, cls_id in detections:
                            if SHOW_DASHBOARD_HUD:
                                class_ids_seen.add(cls_id)

                            # Applica la soglia di confidenza specifica per ogni classe.
                            if cls_id == 0 and score < MIN_CONF_HOLES:
                                continue
                            if cls_id == 1 and score < MIN_CONF_BATTERY:
                                continue
                            if cls_id == 2 and score < MIN_CONF_TRAY:
                                continue
                            if cls_id not in CLASS_NAMES and score < MIN_CONF_UNKNOWN:
                                continue

                            x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)

                            # Scarta i buchi troppo piccoli: probabilmente rumore o texture vassoio.
                            if cls_id == 0:
                                if (x2i - x1i) < MIN_HOLE_SIZE_PX or (y2i - y1i) < MIN_HOLE_SIZE_PX:
                                    continue

                            # Centro del bounding box per i test point-in-region.
                            cx = (x1i + x2i) // 2
                            cy = (y1i + y2i) // 2

                            # FILTRO DI CONTENIMENTO: batterie e buchi devono stare dentro il vassoio.
                            if cls_id in (0, 1):
                                if USE_OPENCV_TRAY_SEGMENTATION:
                                    # Usa il contorno OpenCV se disponibile (più preciso del bbox).
                                    if opencv_tray_i32 is None:
                                        continue  # Nessun contorno: scarta per sicurezza.
                                    if cls_id == 0:
                                        # I buchi devono avere l'intero bbox dentro il poligono con margine.
                                        if not box_inside_polygon_with_margin(
                                            (x1i, y1i, x2i, y2i), opencv_tray_i32, hole_edge_margin_px
                                        ):
                                            continue
                                    else:
                                        # Le batterie: controlla solo il centro (più tollerante).
                                        if cv2.pointPolygonTest(opencv_tray_i32, (cx, cy), False) < 0:
                                            continue
                                else:
                                    # Usa i bounding box del vassoio (meno preciso ma sempre disponibile).
                                    if cls_id == 0:
                                        if not box_inside_boxes_with_margin(
                                            (x1i, y1i, x2i, y2i), tray_boxes, hole_edge_margin_px
                                        ):
                                            continue
                                    else:
                                        if not point_in_boxes(cx, cy, tray_boxes):
                                            continue

                            # Categorizza la detection nel bucket corretto.
                            if cls_id in CLASS_NAMES:
                                color = CLASS_COLORS[cls_id]
                                name  = CLASS_NAMES[cls_id]
                                if cls_id == 2:
                                    # Vassoio: va nella lista separata.
                                    tray_items.append((score, cls_id, x1i, y1i, x2i, y2i, color, name))
                                else:
                                    # Buchi e batterie: candidati per il conteggio slot.
                                    occupied_candidates.append((score, cls_id, x1i, y1i, x2i, y2i, color, name))
                            else:
                                # Classe non riconosciuta: potenziale corpo estraneo.
                                color = (180, 180, 180)
                                name  = f"cls_{cls_id}"
                                unknown_items.append((score, cls_id, x1i, y1i, x2i, y2i, color, name))
                                # Se è dentro il vassoio, è un allarme candidato.
                                if point_in_tray_region(cx, cy, tray_boxes, opencv_tray_i32):
                                    foreign_in_tray_items.append((score, cls_id, x1i, y1i, x2i, y2i))

                        pass2_ms = (time.perf_counter() - t_pass2) * 1000.0

                        # -----------------------------------------------------------
                        # CAP DEGLI SLOT: batterie prima, poi buchi fino a MAX_OCCUPIED_SLOTS
                        # -----------------------------------------------------------
                        # Priorità: le batterie occupano gli slot prima dei buchi.
                        # Se ci sono più rilevamenti del limite, mantieni i più confidenti.
                        t_filter = time.perf_counter()
                        battery_items = sorted(
                            [i for i in occupied_candidates if i[1] == 1], key=lambda d: d[0], reverse=True
                        )
                        hole_items = sorted(
                            [i for i in occupied_candidates if i[1] == 0], key=lambda d: d[0], reverse=True
                        )
                        # Le batterie prendono i primi slot disponibili.
                        selected_battery = battery_items[:MAX_OCCUPIED_SLOTS]
                        # I buchi riempiono solo gli slot rimasti dopo le batterie.
                        remaining_slots  = max(0, MAX_OCCUPIED_SLOTS - len(selected_battery))
                        selected_holes   = hole_items[:remaining_slots]
                        discarded_holes  = max(0, len(hole_items) - len(selected_holes))

                        # Soppressione oggetti estranei che si sovrappongono a oggetti noti.
                        # Un "corpo estraneo" che coincide con una batteria rilevata non è un allarme.
                        known_in_tray_boxes = [
                            (x1i, y1i, x2i, y2i)
                            for _, _, x1i, y1i, x2i, y2i, _, _ in (*selected_battery, *selected_holes)
                        ]
                        if foreign_in_tray_items and known_in_tray_boxes:
                            filtered = []
                            for score, cls_id, x1i, y1i, x2i, y2i in foreign_in_tray_items:
                                ux, uy = (x1i + x2i) // 2, (y1i + y2i) // 2
                                unknown_box = np.array((x1i, y1i, x2i, y2i), dtype=np.float32)
                                # Controlla se il centro dell'oggetto estraneo cade in un box noto.
                                overlaps = point_in_boxes(ux, uy, known_in_tray_boxes)
                                if not overlaps:
                                    # Controlla anche la sovrapposizione IoU con ogni box noto.
                                    for kx1, ky1, kx2, ky2 in known_in_tray_boxes:
                                        if compute_iou(
                                            unknown_box,
                                            np.array((kx1, ky1, kx2, ky2), dtype=np.float32),
                                        ) >= ALARM_UNKNOWN_OVERLAP_IOU_SUPPRESS:
                                            overlaps = True
                                            break
                                if not overlaps:
                                    # L'oggetto estraneo non si sovrappone a nessun oggetto noto.
                                    filtered.append((score, cls_id, x1i, y1i, x2i, y2i))
                            foreign_in_tray_items = filtered

                        filter_ms = (time.perf_counter() - t_filter) * 1000.0

                        # Aggiorna i contatori finali da mostrare nell'HUD.
                        counts[1] = len(selected_battery)
                        counts[0] = len(selected_holes)
                        counts[2] = len(tray_items)
                        unknown_count = len(unknown_items)

                        # -----------------------------------------------------------
                        # DISEGNO — bounding box per tutte le detection accettate
                        # -----------------------------------------------------------
                        t_draw = time.perf_counter()
                        for score, cls_id, x1i, y1i, x2i, y2i, color, name in (
                            *tray_items, *selected_battery, *selected_holes, *unknown_items
                        ):
                            draw_styled_box(overlay, (x1i, y1i, x2i, y2i), color)

                        # Evidenzia i blob di movimento in stato pending (pre-allarme).
                        if motion_pending:
                            for mx1, my1, mx2, my2 in motion_intrusion_boxes:
                                draw_styled_box(overlay, (mx1, my1, mx2, my2), UI_ALERT, label="estraneo?")

                        # -----------------------------------------------------------
                        # LOGICA DI ALLARME — debounce, hold, cooldown, snapshot, comando
                        # -----------------------------------------------------------
                        t_alarm = time.perf_counter()
                        now_ts = time.time()

                        # Allarme da movimento: streak sufficiente di frame con intrusione confermata.
                        motion_alarm_event  = motion_intrusion and (
                            motion_intrusion_streak >= INTRUSION_MOTION_ALARM_MIN_STREAK
                        )
                        # Evento di intrusione: corpo estraneo rilevato OPPURE movimento confermato.
                        has_intrusion_event = bool(foreign_in_tray_items) or motion_alarm_event
                        auto_reset_triggered = False

                        # Auto-reset: se un'intrusione persiste troppo a lungo, l'oggetto estraneo
                        # è diventato parte della scena normale → resetta il modello di sfondo.
                        if has_intrusion_event:
                            if intrusion_persist_start_ts <= 0.0:
                                intrusion_persist_start_ts = now_ts
                            elif (
                                now_ts - intrusion_persist_start_ts
                            ) >= max(0.0, float(args.intrusion_auto_reset_after_seconds)):
                                # Reset completo: tratta l'oggetto come parte dello sfondo.
                                tray_bg_model           = None
                                tray_bg_warmup_frames   = 0
                                motion_pending_streak   = 0
                                motion_intrusion_streak = 0
                                intrusion_bg_lock_active = False
                                intrusion_clear_streak   = 0
                                intrusion_persist_start_ts = now_ts
                                has_intrusion_event  = False
                                motion_alarm_event   = False
                                auto_reset_triggered = True
                                print(
                                    f"[AUTO-RESET] Intrusione persistente > "
                                    f"{float(args.intrusion_auto_reset_after_seconds):.1f}s "
                                    f"(frame={frame_counter})"
                                )
                        else:
                            intrusion_persist_start_ts = 0.0

                        # Sblocca il modello di sfondo quando N frame consecutivi sono puliti.
                        # "Pulito" = nessun movimento pendente + rapporto < 60% della soglia pending.
                        clean_frame = (
                            not motion_pending
                            and not motion_intrusion
                            and motion_ratio < 0.60 * float(args.intrusion_motion_pending_ratio)
                        )
                        if intrusion_bg_lock_active:
                            if clean_frame:
                                intrusion_clear_streak += 1
                                if intrusion_clear_streak >= max(1, int(args.intrusion_lock_clear_frames)):
                                    # Abbastanza frame puliti: sblocca e reinizializza il BG.
                                    intrusion_bg_lock_active = False
                                    intrusion_clear_streak   = 0
                                    tray_bg_model            = None
                                    tray_bg_warmup_frames    = 0
                                    motion_pending_streak    = 0
                                    motion_intrusion_streak  = 0
                            else:
                                intrusion_clear_streak = 0
                        else:
                            intrusion_clear_streak = 0

                        # Debounce: conta i frame consecutivi con intrusione per evitare falsi positivi.
                        alarm_consecutive_hits = (
                            alarm_consecutive_hits + 1 if (alarm_enabled and has_intrusion_event) else 0
                        )

                        if (
                            alarm_enabled
                            and alarm_consecutive_hits >= max(1, int(args.alarm_consecutive_frames))
                            and (now_ts - alarm_last_trigger_ts) >= max(0.0, float(args.alarm_cooldown_seconds))
                        ):
                            # L'allarme si attiva: registra il timestamp e imposta la durata del banner.
                            alarm_last_trigger_ts    = now_ts
                            alarm_banner_until       = now_ts + max(0.0, float(args.alarm_hold_seconds))
                            # Blocca il modello di sfondo: non deve adattarsi all'intruso.
                            intrusion_bg_lock_active = True
                            intrusion_clear_streak   = 0
                            alarm_trigger_count     += 1

                            # Determina la causa dell'allarme per il log e il dashboard.
                            if motion_alarm_event and not foreign_in_tray_items:
                                alarm_last_reason = "motion"
                            elif motion_alarm_event:
                                alarm_last_reason = "unknown+motion"
                            else:
                                alarm_last_reason = "unknown"

                            print(
                                f"[ALARM] Corpo estraneo nel vassoio: causa={alarm_last_reason} "
                                f"n={len(foreign_in_tray_items)} motion={motion_ratio:.3f} "
                                f"frame={frame_counter}"
                            )

                            # Salva uno snapshot JPEG del frame annotato al momento dell'allarme.
                            snapshot_dir = args.alarm_snapshot_dir.strip()
                            if snapshot_dir:
                                try:
                                    os.makedirs(snapshot_dir, exist_ok=True)
                                    snapshot_path = os.path.join(
                                        snapshot_dir, f"alarm_{int(now_ts)}_{frame_counter}.jpg"
                                    )
                                    cv2.imwrite(snapshot_path, overlay)
                                except OSError as exc:
                                    print(f"[WARN] Impossibile salvare snapshot allarme: {exc}")

                            # Esegui il comando shell definito dall'utente per l'allarme.
                            alarm_cmd = args.alarm_command.strip()
                            if alarm_cmd:
                                try:
                                    # Sostituisce i segnaposto {ts}, {frame}, {count} con valori reali.
                                    cmd = alarm_cmd.format(
                                        ts=int(now_ts), frame=frame_counter,
                                        count=len(foreign_in_tray_items),
                                    )
                                except (KeyError, ValueError):
                                    cmd = alarm_cmd
                                try:
                                    subprocess.Popen(cmd, shell=True)
                                except OSError as exc:
                                    print(f"[WARN] Impossibile eseguire alarm-command: {exc}")

                        elif has_intrusion_event:
                            # Fase di debounce: l'allarme non è ancora scattato.
                            # Aggiorna comunque la causa per il dashboard.
                            if motion_alarm_event and not foreign_in_tray_items:
                                alarm_last_reason = "motion"
                            elif motion_alarm_event:
                                alarm_last_reason = "unknown+motion"
                            else:
                                alarm_last_reason = "unknown"
                        elif auto_reset_triggered:
                            alarm_last_reason = "auto_reset"
                        elif motion_pending:
                            alarm_last_reason = "motion_pending"
                        else:
                            alarm_last_reason = "idle"

                        alarm_ms = (time.perf_counter() - t_alarm) * 1000.0

                        # Sincronizza il cicalino GPIO con lo stato del banner di allarme.
                        # alarm_visible è True finché il timer hold non è scaduto.
                        alarm_visible = now_ts <= alarm_banner_until
                        if buzzer is not None:
                            try:
                                buzzer.set_alarm_state(alarm_visible)
                            except OSError as exc:
                                print(f"[WARN] Controllo cicalino fallito: {exc}")
                                buzzer = None  # Disabilita il buzzer per i frame successivi.

                        # Disegna i visual dell'allarme sull'overlay.
                        if alarm_visible:
                            # Evidenzia ogni oggetto estraneo con un box rosso.
                            for score, cls_id, x1i, y1i, x2i, y2i in foreign_in_tray_items:
                                draw_styled_box(overlay, (x1i, y1i, x2i, y2i), UI_ALERT, label="intruso")
                            # Se c'è anche allarme da movimento, evidenzia il vassoio.
                            if motion_alarm_event and best_tray_box is not None:
                                draw_styled_box(
                                    overlay, best_tray_box, UI_ALERT,
                                    label=f"intruso-motion {motion_ratio:.2f}",
                                )
                            # Bordo perimetrale rosso spesso per massima visibilità.
                            draw_alert_frame_border(overlay, UI_ALERT, thickness=10)
                            draw_alarm_banner(overlay, "ALLARME: CORPO ESTRANEO NEL TRAY")
                        elif motion_pending:
                            # Stato pending: bordo sottile come indicazione pre-allarme.
                            draw_alert_frame_border(overlay, UI_ALERT, thickness=4)

                        # Pannello dashboard di allarme (stato, hits, cooldown, ecc.).
                        if alarm_dashboard_enabled:
                            cooldown_remaining = max(
                                0.0, float(args.alarm_cooldown_seconds) - (now_ts - alarm_last_trigger_ts)
                            )
                            draw_alarm_dashboard(
                                overlay,
                                alarm_enabled=alarm_enabled,
                                alarm_visible=alarm_visible,
                                consecutive_hits=alarm_consecutive_hits,
                                required_hits=max(1, int(args.alarm_consecutive_frames)),
                                foreign_count=len(foreign_in_tray_items),
                                motion_ratio=motion_ratio,
                                last_reason=alarm_last_reason,
                                trigger_count=alarm_trigger_count,
                                cooldown_remaining=cooldown_remaining,
                            )

                        # -----------------------------------------------------------
                        # CONTATORE FPS (aggiornato ogni secondo)
                        # -----------------------------------------------------------
                        fps_count += 1
                        elapsed = time.time() - fps_t0
                        if elapsed >= 1.0:
                            fps      = fps_count / elapsed
                            fps_count = 0
                            fps_t0   = time.time()
                            print(f"[FPS] {fps:.2f}")

                        # -----------------------------------------------------------
                        # HUD OVERLAY — dashboard e statistiche a schermo
                        # -----------------------------------------------------------
                        if SHOW_DASHBOARD_HUD:
                            # Dashboard completo: FPS, inferenza, CPU, NPU, conteggi classi.
                            draw_hud(
                                overlay, fps=fps, infer_ms=infer_ms,
                                cpu_usage=cpu_usage, npu_usage=npu_usage,
                                counts=counts, unknown_count=unknown_count,
                                discarded_holes=discarded_holes, class_ids_seen=class_ids_seen,
                            )

                        if show_stats_overlay:
                            # Overlay compatto: solo FPS e latenza di inferenza.
                            draw_compact_stats(overlay, fps=fps, infer_ms=infer_ms)

                        draw_ms = (time.perf_counter() - t_draw) * 1000.0

                        # -----------------------------------------------------------
                        # OUTPUT VIDEO: headless / Wayland / cv2.imshow / UDP
                        # -----------------------------------------------------------
                        show_ms = 0.0
                        if args.headless:
                            # Modalità senza display: salva un JPEG periodicamente in /tmp.
                            if frame_counter % args.headless_save_every == 0:
                                cv2.imwrite(f"/tmp/astrial3_frame_{frame_counter}.jpg", overlay)

                        elif video_writer is not None:
                            # Invia il frame a waylandsink tramite GStreamer.
                            if (frame_counter % args.show_every) == 0:
                                t_show = time.perf_counter()
                                video_writer.write(overlay)
                                show_ms = (time.perf_counter() - t_show) * 1000.0

                        elif (frame_counter % args.show_every) == 0:
                            # Fallback: visualizzazione con cv2.imshow.
                            t_show = time.perf_counter()
                            if args.show_scale < 0.999:
                                # Ridimensiona il preview se richiesto (risparmio risorse UI).
                                new_w = max(1, int(overlay.shape[1] * args.show_scale))
                                new_h = max(1, int(overlay.shape[0] * args.show_scale))
                                overlay_show = cv2.resize(
                                    overlay, (new_w, new_h), interpolation=cv2.INTER_LINEAR
                                )
                            else:
                                overlay_show = overlay
                            cv2.imshow(window_name, overlay_show)
                            # 'q' termina il loop (solo in modalità imshow interattiva).
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                break
                            show_ms = (time.perf_counter() - t_show) * 1000.0

                        # Stream UDP: invia indipendentemente dal display locale.
                        if udp_writer is not None and (frame_counter % args.show_every) == 0:
                            udp_writer.write(overlay)

                        # Log di timing dettagliato ogni 10 frame (utile per il profiling).
                        if frame_counter % 10 == 0:
                            print(
                                f"[TIMING] {frame_counter}: "
                                f"READ={read_ms:.1f} PREP={prep_ms:.1f} "
                                f"INFER={infer_ms:.1f} DECODE={decode_ms:.1f} "
                                f"PASS1={pass1_ms:.1f} MOTION={motion_ms:.1f} "
                                f"OPENCV={opencv_ms:.1f} PASS2={pass2_ms:.1f} "
                                f"FILTER={filter_ms:.1f} ALARM={alarm_ms:.1f} "
                                f"DRAW={draw_ms:.1f} SHOW={show_ms:.1f} "
                                f"TOTAL={frame_ms:.1f} ms"
                            )

                        frame_counter += 1

    except KeyboardInterrupt:
        print("\n[*] Chiusura in corso...")
    finally:
        # Cleanup garantito anche in caso di eccezioni:
        # de-asserisci il GPIO cicalino, rilascia tutti i VideoWriter e la camera.
        if buzzer is not None:
            buzzer.close()
        if video_writer is not None:
            video_writer.release()
        if udp_writer is not None:
            udp_writer.release()
        cap.release()
        if not args.headless and video_writer is None:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
