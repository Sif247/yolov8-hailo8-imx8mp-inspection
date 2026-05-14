# -*- coding: utf-8 -*-
"""
pipelines.py — Generatori di Pipeline GStreamer
================================================
Funzioni factory che restituiscono stringhe di pipeline GStreamer pronte
per essere passate a ``cv2.VideoCapture(..., cv2.CAP_GSTREAMER)`` o
``cv2.VideoWriter(..., cv2.CAP_GSTREAMER, ...)``.

Cos'è GStreamer
---------------
GStreamer è un framework multimediale che permette di costruire pipeline
di elaborazione video concatenando "elementi" (plugin) specializzati.
In questo progetto viene usato per:
  1. Acquisire frame dalla camera con zero copie CPU (DMA buffer)
  2. Convertire il colore con l'acceleratore hardware G2D dell'i.MX8MP
  3. Inviare l'output a schermo via Wayland o in streaming UDP

Tutte le pipeline sono ottimizzate per l'NXP i.MX8M Plus:

Pipeline di acquisizione
------------------------
- **Primaria** (``build_default_gst_pipeline``):
    v4l2src → imxvideoconvert_g2d → BGR
    Usa il convertitore G2D del blocco GPU: zero copie CPU, massima efficienza.
    Richiede i plugin gst-plugins-imx con supporto i.MX.

- **Fallback software** (``build_fallback_gst_pipeline``):
    v4l2src → videoconvert → BGR
    Usa la CPU per la conversione colore. Più carico ma universale,
    funziona anche su PC di sviluppo senza hardware i.MX.

Pipeline di output
------------------
- **Wayland** (``build_wayland_output_pipeline``):
    appsrc → waylandsink
    Invia i frame annotati direttamente al compositor Wayland senza X11.

- **UDP H.264** (``build_udp_stream_pipeline_h264``):
    appsrc → imxh264enc (VPU hardware) → RTP → UDP
    Streaming remoto con codec H.264 accelerato hardware.

- **UDP MJPEG** (``build_udp_stream_pipeline_mjpeg``):
    appsrc → jpegenc (software) → RTP → UDP
    Fallback MJPEG se il VPU non è disponibile.
"""

from __future__ import annotations


# ===========================================================================
# PIPELINE DI ACQUISIZIONE DALLA CAMERA
# ===========================================================================

def build_default_gst_pipeline(camera_index: int, out_w: int, out_h: int) -> str:
    """Pipeline di acquisizione primaria con convertitore hardware G2D dell'i.MX8MP.

    Flusso della pipeline:
        v4l2src (DMA mmap) → YUY2 → queue (1 buffer, leaky) →
        imxvideoconvert_g2d (GPU G2D) → BGRx →
        videoconvert → BGR → appsink (1 buffer, drop)

    Il ``queue max-size-buffers=1 leaky=downstream`` scarta i frame vecchi
    se OpenCV non riesce a consumarli in tempo, garantendo sempre il frame
    più recente (comportamento "always fresh frame").

    ``io-mode=mmap`` usa i buffer DMA del kernel V4L2: i dati del sensore
    non vengono mai copiati fino alla GPU, eliminando copie CPU superflue.

    Args:
        camera_index: Numero del dispositivo V4L2 (es. ``3`` → ``/dev/video3``).
        out_w:        Larghezza di acquisizione richiesta in pixel.
        out_h:        Altezza di acquisizione richiesta in pixel.

    Returns:
        Stringa di pipeline GStreamer per ``cv2.VideoCapture``.
    """
    return (
        f"v4l2src device=/dev/video{camera_index} io-mode=mmap "
        # Negozia il formato YUY2 con la camera alla risoluzione e framerate richiesti.
        f"! video/x-raw,format=YUY2,width={out_w},height={out_h},framerate=30/1 "
        # Buffer singolo con leak: se OpenCV è in ritardo, il frame vecchio viene scartato.
        "! queue max-size-buffers=1 leaky=downstream "
        # Conversione hardware YUY2 → BGRx tramite il blocco G2D della GPU i.MX.
        "! imxvideoconvert_g2d ! video/x-raw,format=BGRx "
        # Conversione software BGRx → BGR (rimuove il canale alfa).
        "! videoconvert ! video/x-raw,format=BGR "
        # Appsink: consegna i frame a OpenCV. drop=true e max-buffers=1 garantiscono latenza minima.
        "! appsink drop=true max-buffers=1 sync=false"
    )


def build_fallback_gst_pipeline(camera_index: int, out_w: int, out_h: int) -> str:
    """Pipeline di acquisizione fallback via software (senza plugin i.MX specifici).

    Usata automaticamente quando ``imxvideoconvert_g2d`` non è disponibile,
    tipicamente su PC di sviluppo o build Yocto upstream senza i layer NXP.
    La conversione colore YUY2 → BGR avviene via CPU con ``videoconvert``.

    Rispetto alla pipeline primaria, consuma più CPU ma è universale
    e non richiede nessun plugin hardware proprietario.

    Args:
        camera_index: Numero del dispositivo V4L2.
        out_w:        Larghezza di acquisizione richiesta in pixel.
        out_h:        Altezza di acquisizione richiesta in pixel.

    Returns:
        Stringa di pipeline GStreamer per ``cv2.VideoCapture``.
    """
    return (
        f"v4l2src device=/dev/video{camera_index} io-mode=mmap "
        f"! video/x-raw,format=YUY2,width={out_w},height={out_h},framerate=30/1 "
        "! queue max-size-buffers=1 leaky=downstream "
        # Conversione software: più carico CPU ma funziona ovunque.
        "! videoconvert ! video/x-raw,format=BGR "
        "! appsink drop=true max-buffers=1 sync=false"
    )


# ===========================================================================
# PIPELINE DI OUTPUT VIDEO
# ===========================================================================

def build_wayland_output_pipeline(width: int, height: int, fps: int = 30) -> str:
    """Pipeline GStreamer per visualizzare i frame BGR su una superficie Wayland.

    OpenCV scrive i frame annotati nell'elemento ``appsrc``; ``waylandsink``
    li consegna al compositor Wayland che gestisce la composizione a schermo.

    Vantaggi rispetto a ``cv2.imshow``:
    - Nessun overhead X11 o XWayland sul sistema embedded.
    - Il compositor gestisce direttamente la finestra → meno latenza.
    - Compatibile con ambienti Wayland puri (Weston, GNOME Wayland, ecc.).

    Args:
        width:  Larghezza dei frame in pixel.
        height: Altezza dei frame in pixel.
        fps:    Frame rate target usato per la negoziazione delle caps.

    Returns:
        Stringa di pipeline GStreamer per ``cv2.VideoWriter``.
    """
    return (
        # appsrc: OpenCV inserisce i frame BGR in questa sorgente virtuale.
        f"appsrc is-live=true block=false format=time do-timestamp=true "
        f"! video/x-raw,format=BGR,width={width},height={height},framerate={fps}/1 "
        # Queue con leak: se waylandsink è in ritardo, i frame vecchi vengono scartati.
        "! queue max-size-buffers=1 leaky=downstream "
        # Conversione BGR → formato nativo del compositor (spesso ARGB o NV12).
        "! videoconvert ! waylandsink sync=false"
    )


# ===========================================================================
# PIPELINE DI STREAMING UDP
# ===========================================================================

def build_udp_stream_pipeline_h264(
    host: str, port: int, width: int, height: int, fps: int = 30
) -> str:
    """Pipeline di streaming UDP con encoder H.264 hardware (VPU i.MX8MP).

    Usa ``imxh264enc``, l'encoder H.264 del Video Processing Unit (VPU)
    integrato nell'i.MX8MP. Rispetto a un encoder software (x264):
    - Quasi zero carico CPU.
    - Latenza di encoding ridotta.
    - Richiede gst-plugins-imx con supporto VPU.

    I frame vengono pacchettizzati in RTP e inviati via UDP.
    Per ricevere lo stream su PC usare GStreamer o FFmpeg:

        # GStreamer (ricezione):
        gst-launch-1.0 udpsrc port=5000 ! "application/x-rtp,payload=96" \\
            ! rtpjitterbuffer ! rtph264depay ! avdec_h264 ! autovideosink

        # FFmpeg (ricezione):
        ffplay -protocol_whitelist file,udp,rtp udp://@:5000

    Args:
        host:   Indirizzo IP di destinazione (es. ``"192.168.1.50"``).
        port:   Porta UDP di destinazione.
        width:  Larghezza dei frame in pixel.
        height: Altezza dei frame in pixel.
        fps:    Frame rate target.

    Returns:
        Stringa di pipeline GStreamer per ``cv2.VideoWriter``.
    """
    return (
        f"appsrc is-live=true block=false format=time do-timestamp=true "
        f"! video/x-raw,format=BGR,width={width},height={height},framerate={fps}/1 "
        "! queue max-size-buffers=1 leaky=downstream "
        # Conversione BGR → NV12: l'encoder VPU richiede formato YUV semiplanare.
        "! videoconvert ! video/x-raw,format=NV12 "
        # Encoding H.264 hardware tramite VPU i.MX8MP.
        "! imxh264enc ! video/x-h264,stream-format=byte-stream "
        # Pacchettizzazione RTP H.264. config-interval=1 inserisce SPS/PPS ogni GOP.
        "! rtph264pay config-interval=1 "
        # Aggiunte intestazioni stream RTP.
        "! rtpstreampay "
        # Invio UDP alla destinazione remota.
        f"! udpsink host={host} port={port} sync=false"
    )


def build_udp_stream_pipeline_mjpeg(
    host: str, port: int, width: int, height: int, fps: int = 30
) -> str:
    """Pipeline di streaming UDP con encoder MJPEG software (fallback universale).

    Usa ``jpegenc`` da gst-plugins-good, sempre disponibile.
    MJPEG ha una compressione molto più bassa di H.264 (più banda richiesta)
    ma non richiede hardware VPU e funziona su qualsiasi sistema.

    NOTA: ``rtpjpegpay`` richiede input YUV, NON BGR. Quindi prima di
    ``jpegenc`` è necessario convertire in I420 (YUV planar 4:2:0).

    Per ricevere su PC con VLC: aprire ``udp://@:5000`` come stream RTP.

    Args:
        host:   Indirizzo IP di destinazione.
        port:   Porta UDP di destinazione.
        width:  Larghezza dei frame in pixel.
        height: Altezza dei frame in pixel.
        fps:    Frame rate target.

    Returns:
        Stringa di pipeline GStreamer per ``cv2.VideoWriter``.
    """
    return (
        f"appsrc is-live=true block=false format=time do-timestamp=true "
        f"! video/x-raw,format=BGR,width={width},height={height},framerate={fps}/1 "
        "! queue max-size-buffers=1 leaky=downstream "
        # Conversione BGR → I420 richiesta da rtpjpegpay.
        "! videoconvert ! video/x-raw,format=I420 "
        # Encoding JPEG software con qualità al 70% (buon compromesso dimensione/qualità).
        "! jpegenc quality=70 "
        # Pacchettizzazione RTP per JPEG.
        "! rtpjpegpay "
        "! rtpstreampay "
        f"! udpsink host={host} port={port} sync=false"
    )


def build_udp_stream_pipeline(
    host: str, port: int, width: int, height: int, fps: int = 30
) -> str:
    """Punto di ingresso pubblico per la pipeline di streaming UDP.

    Restituisce la pipeline H.264 hardware (preferita).
    Chi vuole il fallback automatico H.264 → MJPEG deve chiamare
    le funzioni specifiche ``build_udp_stream_pipeline_h264`` e
    ``build_udp_stream_pipeline_mjpeg`` in sequenza (come fa il main).

    Args:
        host:   Indirizzo IP di destinazione.
        port:   Porta UDP di destinazione.
        width:  Larghezza dei frame in pixel.
        height: Altezza dei frame in pixel.
        fps:    Frame rate target.

    Returns:
        Stringa di pipeline GStreamer H.264 per ``cv2.VideoWriter``.
    """
    return build_udp_stream_pipeline_h264(host, port, width, height, fps)
