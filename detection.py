# -*- coding: utf-8 -*-
"""
detection.py — Utilità di Rilevamento YOLOv8
=============================================
Implementazione CPU-side (NumPy + OpenCV) dell'intera pipeline di
post-processing YOLOv8, progettata per girare sull'host in parallelo
con l'NPU Hailo-8.

Come funziona il rilevamento oggetti con YOLOv8
------------------------------------------------
Il modello YOLOv8 produce in output due tensori principali:
  - **Regression head** (reg): per ogni anchor, 64 valori che rappresentano
    4 distribuzioni di probabilità (DFL) su 16 bin ciascuna → distanze
    sinistra, sopra, destra, sotto dal centro dell'anchor.
  - **Classification head** (cls): per ogni anchor, N probabilità di classe.

La pipeline di post-processing è:
  1. **Letterbox** → ridimensiona il frame di input mantenendo le proporzioni
  2. **DFL decode** → converte le distribuzioni in coordinate (x1,y1,x2,y2)
  3. **NMS** → Non-Maximum Suppression per eliminare i duplicati
  4. **Filtri geometrici** → verifica che buchi e batterie siano nel vassoio
  5. **Segmentazione tray** (opzionale) → affina il bounding box del vassoio

Tutti i risultati sono in coordinate pixel del frame originale (prima del letterbox).

Struttura delle coordinate
---------------------------
- Input modello: (larghezza_input, altezza_input) tipicamente 640×640
- Frame camera:  (larghezza_camera, altezza_camera) tipicamente 1280×720
- Il letterbox aggiunge padding grigio e scala → LetterboxInfo traccia la trasformazione
- Il decoder inverte la trasformazione → coordinate nel frame originale
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


# ===========================================================================
# STRUTTURE DATI
# ===========================================================================

@dataclass
class LetterboxInfo:
    """Memorizza la trasformazione applicata da :func:`letterbox`.

    Questa struttura permette di invertire il letterbox dopo l'inferenza
    per riportare le coordinate dei bounding box nel frame originale.

    Attributi:
        scale: Fattore di scala uniforme applicato a entrambi gli assi.
               Es. 0.5625 per 1280×720 → 640×360 all'interno di 640×640.
        pad_x: Padding orizzontale aggiunto su ciascun lato (pixel).
        pad_y: Padding verticale aggiunto su ciascun lato (pixel).
    """
    scale: float
    pad_x: int
    pad_y: int


# ===========================================================================
# PRE-PROCESSING IMMAGINE
# ===========================================================================

def letterbox(
    image: np.ndarray,
    target_size: tuple[int, int],
) -> tuple[np.ndarray, LetterboxInfo]:
    """Ridimensiona l'immagine alla dimensione target con padding che preserva le proporzioni.

    Il letterbox è necessario perché il modello YOLOv8 accetta solo immagini
    di dimensione fissa (es. 640×640). Un semplice resize distorcerebbe
    le proporzioni degli oggetti, rendendo il rilevamento meno accurato.

    Processo:
      1. Calcola il fattore di scala per far stare l'immagine nel target
         senza distorsioni (prende il minimo tra scala orizzontale e verticale).
      2. Ridimensiona l'immagine con il fattore calcolato.
      3. Crea un canvas grigio (valore 114) della dimensione target.
      4. Centra l'immagine ridimensionata nel canvas.

    Il valore di riempimento 114 è quello usato in fase di training YOLO,
    quindi il modello è "abituato" a vederlo e lo ignora.

    Args:
        image:       Frame BGR di input (H × L × 3).
        target_size: ``(larghezza, altezza)`` del tensore di input del modello.

    Returns:
        Tupla ``(immagine_paddata, LetterboxInfo)`` dove LetterboxInfo
        permette di invertire la trasformazione dopo l'inferenza.
    """
    target_w, target_h = target_size
    h, w = image.shape[:2]

    # Scala che preserva le proporzioni: usa il fattore più piccolo tra i due assi.
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)

    # Ridimensiona mantenendo le proporzioni.
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Calcola il padding necessario per centrare l'immagine nel canvas target.
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2

    # Crea il canvas grigio e incolla l'immagine ridimensionata al centro.
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    return canvas, LetterboxInfo(scale=scale, pad_x=pad_x, pad_y=pad_y)


# ===========================================================================
# UTILITÀ GEOMETRICHE
# ===========================================================================

def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Calcola l'Intersection-over-Union tra due bounding box.

    L'IoU (o Jaccard Index) misura la sovrapposizione tra due rettangoli.
    Varia tra 0 (nessuna sovrapposizione) e 1 (perfetta coincidenza).
    Viene usato da NMS per decidere quali box eliminare, e dal tracker
    del vassoio per verificare la stabilità tra frame successivi.

    Formula: IoU = Area(Intersezione) / Area(Unione)

    Args:
        box1: Array ``[x1, y1, x2, y2]`` in pixel.
        box2: Array ``[x1, y1, x2, y2]`` in pixel.

    Returns:
        Valore IoU nell'intervallo ``[0, 1]``.
    """
    x1, y1, x2, y2 = box1
    x1p, y1p, x2p, y2p = box2

    # Calcolo dell'area di intersezione.
    xi1, yi1 = max(x1, x1p), max(y1, y1p)   # Angolo in alto a sinistra dell'intersezione.
    xi2, yi2 = min(x2, x2p), min(y2, y2p)   # Angolo in basso a destra dell'intersezione.
    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)

    # Calcolo dell'area di unione.
    a1 = max(0.0, x2 - x1)   * max(0.0, y2 - y1)
    a2 = max(0.0, x2p - x1p) * max(0.0, y2p - y1p)
    union = a1 + a2 - inter   # Unione = somma aree - intersezione (evita doppio conteggio).

    return inter / union if union > 0 else 0.0


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Non-Maximum Suppression (NMS) greedy per eliminare i box duplicati.

    NMS è fondamentale nel rilevamento oggetti perché il modello YOLO produce
    spesso più box sovrapposti per lo stesso oggetto. NMS mantiene solo il
    box con la confidenza più alta per ogni raggruppamento sovrapposto.

    Algoritmo:
      1. Ordina i box per confidenza decrescente.
      2. Prendi il box con confidenza più alta (keep).
      3. Calcola l'IoU tra questo box e tutti i rimanenti.
      4. Scarta i box con IoU > soglia (troppo sovrapposti → stessa rilevazione).
      5. Ripeti dal passo 2 con i box rimanenti.

    Args:
        boxes:   Array ``(N, 4)`` di box ``[x1, y1, x2, y2]``.
        scores:  Array ``(N,)`` di confidenze.
        iou_thr: Soglia IoU sopra cui due box sono considerati duplicati.
                 Tipicamente 0.5–0.7 per detection.

    Returns:
        Lista degli indici dei box mantenuti, ordinati per confidenza decrescente.
    """
    if len(boxes) == 0:
        return []

    # Ordina per confidenza decrescente: il migliore viene valutato per primo.
    order = np.argsort(scores)[::-1]
    keep: list[int] = []

    # Pre-calcola le aree di tutti i box per efficienza.
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    while len(order) > 0:
        i = int(order[0])
        keep.append(i)        # Il box corrente è il migliore: lo manteniamo.
        if len(order) == 1:
            break              # Non ci sono altri box da confrontare.

        rest = order[1:]       # Box rimanenti da confrontare con il corrente.

        # Calcolo efficiente dell'IoU tra box i e tutti i box rimanenti.
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter

        # Divisione sicura: se union è zero, IoU = 0 (nessuna sovrapposizione).
        ious = np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float32), where=union > 0)

        # Mantieni solo i box con IoU <= soglia (non sovrapposti al box corrente).
        order = rest[ious <= iou_thr]

    return keep


def filter_overlapping(
    detections: list[tuple[float, float, float, float, float, int]],
    max_iou: float,
) -> list[tuple[float, float, float, float, float, int]]:
    """Rimuove detection che si sovrappongono tra loro, anche tra classi diverse.

    Il decoder NMS standard lavora per classe: una batteria non sopprime mai
    un altro oggetto di classe diversa. Questo filtro applica invece un NMS
    greedy globale (cross-classe): se due box di qualsiasi classe si sovrappongono
    oltre ``max_iou``, viene scartato quello con confidenza più bassa.

    Usare ``max_iou=0.0`` per eliminare qualsiasi sovrapposizione (i box non si
    toccano); valori come 0.05–0.10 tollerano contatti minimi dovuti all'imprecisione
    del bounding box senza sopprimere detection legittime adiacenti.

    Args:
        detections: Lista ``(x1, y1, x2, y2, score, class_id)`` ordinata per
                    score decrescente.
        max_iou:    Soglia IoU massima tollerata tra due detection mantenute.
                    Valori utili: 0.0 (nessun contatto), 0.05–0.10 (margine minimo).
                    Passare 1.0 per disabilitare il filtro.

    Returns:
        Sottolista filtrata con lo stesso ordinamento.
    """
    if max_iou >= 1.0 or not detections:
        return detections

    boxes  = np.array([[d[0], d[1], d[2], d[3]] for d in detections], dtype=np.float32)
    scores = np.array([d[4] for d in detections], dtype=np.float32)
    keep_idx = nms(boxes, scores, max_iou)
    return [detections[i] for i in keep_idx]


def filter_min_center_distance(
    detections: list[tuple[float, float, float, float, float, int]],
    min_dist_px: float,
) -> list[tuple[float, float, float, float, float, int]]:
    """Rimuove detection i cui centri sono troppo vicini tra loro.

    Scorre le detection ordinate per confidenza decrescente (come le restituisce
    il decoder). Per ogni detection calcola il centro e la scarta se un'altra
    detection già accettata ha il centro a meno di ``min_dist_px`` pixel.
    In questo modo, tra due detection "gemelle" ravvicinate, viene mantenuta
    quella con confidenza più alta.

    Args:
        detections:  Lista ``(x1, y1, x2, y2, score, class_id)`` ordinata per
                     score decrescente (l'ordine del decoder è già quello).
        min_dist_px: Distanza minima in pixel tra centri di detection diverse.
                     Usare 0 per disabilitare il filtro.

    Returns:
        Sottolista filtrata con lo stesso ordinamento.
    """
    if min_dist_px <= 0 or not detections:
        return detections

    kept: list[tuple[float, float, float, float, float, int]] = []
    kept_cx: list[float] = []
    kept_cy: list[float] = []
    min_dist_sq = min_dist_px * min_dist_px

    for det in detections:
        cx = (det[0] + det[2]) * 0.5
        cy = (det[1] + det[3]) * 0.5
        too_close = any(
            (cx - ox) ** 2 + (cy - oy) ** 2 < min_dist_sq
            for ox, oy in zip(kept_cx, kept_cy)
        )
        if not too_close:
            kept.append(det)
            kept_cx.append(cx)
            kept_cy.append(cy)

    return kept


def point_in_boxes(px: int, py: int, boxes: list[tuple[int, int, int, int]]) -> bool:
    """Verifica se il punto (px, py) è contenuto in almeno uno dei box dati.

    Usato per verificare rapidamente se il centro di un bounding box
    (batteria, oggetto sconosciuto) cade dentro il vassoio.

    Args:
        px, py: Coordinate del punto in pixel.
        boxes:  Lista di box ``(x1, y1, x2, y2)``.

    Returns:
        ``True`` se il punto è dentro almeno un box.
    """
    for x1, y1, x2, y2 in boxes:
        if x1 <= px <= x2 and y1 <= py <= y2:
            return True
    return False


def box_inside_boxes_with_margin(
    box: tuple[int, int, int, int],
    tray_boxes: list[tuple[int, int, int, int]],
    margin_px: int,
) -> bool:
    """Verifica che un box sia completamente contenuto in un box del vassoio, con margine.

    Per i buchi (holes) usiamo un controllo più stringente rispetto alle batterie:
    il bounding box del buco deve stare COMPLETAMENTE dentro il vassoio (non solo
    il centro). Questo elimina i falsi positivi causati dal bordo del vassoio
    stesso che il modello può classificare come "buco".

    Il margine ``margin_px`` restringe il vassoio di N pixel per ogni lato
    prima del test: un buco "a filo bordo" del vassoio viene scartato.

    Esempio visivo (margin=5px):
        Vassoio originale:  [100, 100, 500, 400]
        Vassoio ristretto:  [105, 105, 495, 395]
        Il buco deve stare interamente in [105, 105, 495, 395].

    Args:
        box:        Box da testare ``(x1, y1, x2, y2)``.
        tray_boxes: Lista dei box del vassoio rilevati da YOLO.
        margin_px:  Margine in pixel per restringere il vassoio.

    Returns:
        ``True`` se il box è completamente contenuto in almeno un vassoio ristretto.
    """
    bx1, by1, bx2, by2 = box
    for tx1, ty1, tx2, ty2 in tray_boxes:
        # Verifica che tutti e quattro i lati del box siano dentro il vassoio ristretto.
        if (
            bx1 >= (tx1 + margin_px)
            and by1 >= (ty1 + margin_px)
            and bx2 <= (tx2 - margin_px)
            and by2 <= (ty2 - margin_px)
        ):
            return True
    return False


def box_inside_polygon_with_margin(
    box: tuple[int, int, int, int],
    polygon: np.ndarray | None,
    margin_px: int,
) -> bool:
    """Verifica che un box sia completamente dentro un poligono con margine minimo.

    Usato quando la segmentazione OpenCV del vassoio è attiva (``USE_OPENCV_TRAY_SEGMENTATION=True``).
    In quel caso il contorno del vassoio è un poligono (non necessariamente rettangolare)
    e la verifica di contenimento è più precisa ma più costosa.

    Il test viene eseguito sui quattro angoli + centro del box:
    tutti e 5 i punti devono essere a distanza >= ``margin_px`` dal bordo del poligono.

    Args:
        box:       Box da testare ``(x1, y1, x2, y2)``.
        polygon:   Contorno OpenCV come array ``(N, 1, 2)`` o ``(N, 2)`` di interi.
                   Passare ``None`` per ottenere sempre ``False``.
        margin_px: Distanza minima richiesta dal bordo del poligono.

    Returns:
        ``True`` solo se tutti i punti di test soddisfano il vincolo sul margine.
    """
    if polygon is None:
        return False  # Nessun poligono disponibile: impossibile verificare.

    x1, y1, x2, y2 = box
    # Punti di test: 4 angoli + centro del box.
    punti_di_test = (
        (x1, y1), (x2, y1), (x1, y2), (x2, y2),
        ((x1 + x2) // 2, (y1 + y2) // 2),
    )
    for px, py in punti_di_test:
        # pointPolygonTest con measureDist=True restituisce la distanza con segno:
        # positivo = dentro, negativo = fuori, zero = sul bordo.
        if cv2.pointPolygonTest(polygon, (int(px), int(py)), True) < float(margin_px):
            return False  # Questo punto è fuori o troppo vicino al bordo.
    return True


# ===========================================================================
# SEGMENTAZIONE TRAY VIA OPENCV
# Raffinamento opzionale del bounding box YOLO con rilevamento dei contorni.
# ===========================================================================

def detect_tray_opencv(
    frame: np.ndarray,
    roi_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray | None:
    """Individua il contorno preciso del vassoio tramite rilevamento dei bordi OpenCV.

    Questa funzione è un raffin amento opzionale: il modello YOLO individua il
    vassoio con un bounding box rettangolare, ma il vassoio reale può essere
    ruotato o avere una forma leggermente diversa. OpenCV permette di trovare
    il contorno effettivo.

    Algoritmo:
      1. Converti in scala di grigi e applica blur gaussiano (riduce il rumore).
      2. Canny edge detection → bordi netti.
      3. Chiusura morfologica → colma i gap nei bordi.
      4. Trova il contorno più grande (il vassoio).
      5. Approssima con un poligono: se ha 4 lati usa quello,
         altrimenti usa il rettangolo minimo con area (minAreaRect).

    Questa funzione è attiva solo quando ``USE_OPENCV_TRAY_SEGMENTATION=True``
    in ``config.py``. Disabilitare in condizioni di luce critica (riflessi,
    luce solare diretta) dove Canny produce risultati inaffidabili.

    Args:
        frame:   Frame BGR completo dalla camera.
        roi_box: Se fornito, elabora solo la sub-regione ``(x1, y1, x2, y2)``
                 del frame e restituisce coordinate nel frame intero.
                 Passare ``None`` per elaborare l'intero frame.

    Returns:
        Array intero di forma ``(4, 2)`` con i quattro vertici del vassoio
        in coordinate pixel del frame completo, oppure ``None`` se non trovato.
    """
    x_off, y_off = 0, 0
    work = frame  # Regione su cui lavorare (intero frame o sub-regione).

    # Se fornita una ROI, ritaglia il frame per limitare l'elaborazione.
    if roi_box is not None:
        x1, y1, x2, y2 = roi_box
        h, w = frame.shape[:2]
        # Clamp delle coordinate per non uscire dai bordi del frame.
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(0, min(w, int(x2)))
        y2 = max(0, min(h, int(y2)))
        if x2 <= x1 or y2 <= y1:
            return None  # ROI degenere (dimensione zero): nulla da elaborare.
        work = frame[y1:y2, x1:x2]
        x_off, y_off = x1, y1  # Offset per riportare in coordinate del frame intero.

    # Conversione in scala di grigi e riduzione rumore.
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (13, 13), 1)    # Kernel 13×13 per smoothing aggressivo.

    # Rilevamento bordi con Canny. Soglie 60/120 calibrate per superfici plastiche.
    edges = cv2.Canny(blur, 60, 120)

    # Chiusura morfologica: colma i gap nei bordi (il vassoio ha spesso bordi discontinui).
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (27, 27))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # Trova tutti i contorni esterni (RETR_EXTERNAL = solo contorni più esterni).
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None  # Nessun contorno trovato.

    # Prendi il contorno più grande: dovrebbe essere il vassoio.
    largest = max(contours, key=cv2.contourArea)

    # Controlla che il contorno abbia un'area minima ragionevole.
    min_area = (
        100_000 if roi_box is None          # Area minima nel frame intero.
        else max(5_000.0, 0.10 * float(work.shape[0] * work.shape[1]))  # 10% della ROI.
    )
    if cv2.contourArea(largest) < min_area:
        return None  # Contorno troppo piccolo: probabilmente rumore.

    # Calcola il guscio convesso e approssima con un poligono.
    hull = cv2.convexHull(largest)
    epsilon = 0.02 * cv2.arcLength(hull, True)  # Tolleranza = 2% del perimetro.
    approx = cv2.approxPolyDP(hull, epsilon, True)

    if len(approx) > 4:
        # Il poligono ha troppi lati (bordo dentellato): usa il rettangolo minimo con area.
        rect = cv2.minAreaRect(hull)
        box = np.int32(cv2.boxPoints(rect))
        box[:, 0] += x_off  # Riporta in coordinate del frame intero.
        box[:, 1] += y_off
        return box

    if len(approx) == 4:
        # Quadrilatero perfetto: usalo direttamente.
        pts = np.int32(approx.reshape(4, 2))
        pts[:, 0] += x_off
        pts[:, 1] += y_off
        return pts

    return None  # Meno di 4 vertici: forma non riconoscibile come vassoio.


def point_in_tray_region(
    px: int,
    py: int,
    tray_boxes: list[tuple[int, int, int, int]],
    opencv_tray: np.ndarray | None,
) -> bool:
    """Verifica se il punto ``(px, py)`` è dentro una qualsiasi regione del vassoio.

    Controlla prima i bounding box YOLO (test rapido O(n)), poi il poligono
    OpenCV (test preciso ma più costoso). Questo ordine ottimizza le prestazioni.

    Args:
        px, py:      Coordinate del punto in pixel (frame intero).
        tray_boxes:  Bounding box YOLO del vassoio.
        opencv_tray: Contorno OpenCV del vassoio (array int32), oppure ``None``.

    Returns:
        ``True`` se il punto è dentro almeno una regione del vassoio.
    """
    # Test rapido con i box YOLO (rettangolo allineato agli assi).
    if point_in_boxes(px, py, tray_boxes):
        return True
    # Test preciso con il poligono OpenCV (se disponibile).
    if opencv_tray is not None:
        return cv2.pointPolygonTest(opencv_tray.astype(np.int32), (px, py), False) >= 0
    return False


# ===========================================================================
# FUNZIONI DI ATTIVAZIONE
# Per convertire i valori raw dei tensori in probabilità [0, 1].
# ===========================================================================

def sigmoid(values: np.ndarray) -> np.ndarray:
    """Sigmoid element-wise, clippata a [-40, 40] per evitare overflow.

    σ(x) = 1 / (1 + e^(-x))

    Converte logit (valori reali arbitrari) in probabilità nell'intervallo [0, 1].
    Usata quando il modello restituisce logit invece di probabilità normalizzate.
    Il clipping a ±40 evita overflow di float64 (e^40 ≈ 2.4×10^17, gestibile;
    e^41 può causare overflow a seconda della piattaforma).
    """
    values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax numericamente stabile lungo l'asse specificato.

    softmax(x_i) = e^(x_i) / Σ e^(x_j)

    La stabilizzazione numerica sottrae il massimo prima di esponenziare,
    evitando overflow mantenendo il risultato matematicamente identico.
    Usata nel decoder DFL per convertire le distribuzioni di probabilità
    sui 16 bin in pesi normalizzati.

    Args:
        values: Tensore di input.
        axis:   Asse lungo cui normalizzare (default: ultimo asse).

    Returns:
        Tensore con le stesse dimensioni di ``values``, valori in [0, 1] che
        sommano a 1 lungo ``axis``.
    """
    # Sottrarre il massimo per stabilità numerica (non cambia il risultato).
    values = values - np.max(values, axis=axis, keepdims=True)
    exp_v = np.exp(values)
    return exp_v / np.sum(exp_v, axis=axis, keepdims=True)


def to_prob(values: np.ndarray) -> np.ndarray:
    """Converte valori raw in probabilità [0, 1], auto-rilevando il tipo di input.

    Gestisce sia modelli che restituiscono logit (valori fuori da [0, 1])
    sia modelli che restituiscono già probabilità (valori in [0, 1]).
    L'euristica controlla se i valori sono già nell'intervallo [0, 1]:
    se sì, li restituisce invariati; altrimenti applica sigmoid.

    Questo permette al decoder di funzionare con modelli di diversi export
    senza configurazione manuale.
    """
    if values.size == 0:
        return values
    v_min = float(np.nanmin(values))
    v_max = float(np.nanmax(values))
    # Se i valori sono già nell'intervallo [0, 1] (con piccola tolleranza),
    # sono già probabilità: non applicare sigmoid.
    if v_min < -0.01 or v_max > 1.01:
        return sigmoid(values)  # Logit → probabilità.
    return values  # Già probabilità: restituire invariato.


# ===========================================================================
# DECODER YOLOv8 DFL (Distribution Focal Loss)
# ===========================================================================

# Indici pre-calcolati dei 16 bin per la testa di regressione DFL.
# YOLOv8 usa 16 bin per ogni lato del box (sinistra, sopra, destra, sotto).
# La somma pesata dei bin (valore atteso della distribuzione) dà la distanza
# in unità di stride dal centro dell'anchor al bordo del box.
DFL_BINS = np.arange(16, dtype=np.float32)


@lru_cache(maxsize=8)
def build_centers_and_strides(
    input_h: int, input_w: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-calcola le coordinate dei centri degli anchor e gli stride per tutti i livelli FPN.

    YOLOv8 usa una Feature Pyramid Network (FPN) con tre livelli di stride:
    - Stride 8:  griglia fitta → rileva oggetti piccoli (buchi piccoli)
    - Stride 16: griglia media → rileva oggetti medi (batterie)
    - Stride 32: griglia rada  → rileva oggetti grandi (vassoio)

    Per un input 640×640:
    - Stride 8:  80×80 = 6400 anchors
    - Stride 16: 40×40 = 1600 anchors
    - Stride 32: 20×20 =  400 anchors
    - Totale: 8400 anchors

    I risultati sono memorizzati nella cache (lru_cache) perché la dimensione
    di input è fissa e questo calcolo non deve essere ripetuto ogni frame.

    Args:
        input_h: Altezza dell'input del modello in pixel.
        input_w: Larghezza dell'input del modello in pixel.

    Returns:
        Tre array flat: ``(centers_x, centers_y, stride_vals)`` di lunghezza
        uguale al numero totale di anchor (tipicamente 8400 per 640×640).
    """
    strides = (8, 16, 32)   # Stride dei tre livelli FPN di YOLOv8.
    centers_x, centers_y, stride_vals = [], [], []

    for stride in strides:
        grid_h = input_h // stride  # Numero di righe della griglia a questo stride.
        grid_w = input_w // stride  # Numero di colonne della griglia.
        for gy in range(grid_h):
            for gx in range(grid_w):
                # Il centro di ogni cella della griglia è a (gx+0.5, gy+0.5) × stride.
                centers_x.append((gx + 0.5) * stride)
                centers_y.append((gy + 0.5) * stride)
                stride_vals.append(stride)

    return (
        np.array(centers_x,   dtype=np.float32),
        np.array(centers_y,   dtype=np.float32),
        np.array(stride_vals, dtype=np.float32),
    )


def decode_dfl_outputs(
    reg_raw: np.ndarray,
    cls_raw: np.ndarray,
    lb: LetterboxInfo,
    input_size: tuple[int, int],
    frame_shape: tuple[int, int],
    conf_thr: float,
    iou_thr: float,
    min_area: float,
    max_dets: int,
    topk_anchors: int,
) -> list[tuple[float, float, float, float, float, int]]:
    """Decodifica la testa DFL di YOLOv8 in una lista di rilevamenti.

    Questo è il percorso nativo per il formato di output Hailo: due tensori
    separati, uno per la regressione e uno per la classificazione.

    Processo di decodifica:
      1. Reshape dei tensori in (N_anchor, feature_dim).
      2. Conversione logit → probabilità per la testa di classificazione.
      3. Pre-filtro top-K (opzionale) per ridurre il carico CPU.
      4. Softmax sui 16 bin DFL → valore atteso = distanza in pixel.
      5. Calcolo coordinate box: centro_anchor ± distanza × stride.
      6. Inversione del letterbox → coordinate nel frame originale.
      7. Filtraggio per confidenza e area minima.
      8. NMS per classe → lista finale di rilevamenti.

    La formula DFL per la coordinata sinistra del box è:
        x1 = cx - Σ(softmax(reg[anchor, 0, :]) × [0,1,...,15]) × stride

    Args:
        reg_raw:      Tensore grezzo della testa di regressione ``(..., N, 64)``.
        cls_raw:      Tensore grezzo della testa di classificazione ``(..., N, C)``.
        lb:           Info letterbox da :func:`letterbox`.
        input_size:   ``(altezza, larghezza)`` dell'input del modello.
        frame_shape:  ``(altezza, larghezza)`` del frame originale della camera.
        conf_thr:     Confidenza minima per mantenere un rilevamento.
        iou_thr:      Soglia IoU per NMS.
        min_area:     Area minima del box (pixel²) per mantenere un rilevamento.
        max_dets:     Numero massimo di rilevamenti da restituire.
        topk_anchors: Pre-filtra ai top-K anchor per punteggio (0 = disabilitato).
                      Riduce il carico CPU della softmax DFL.

    Returns:
        Lista di tuple ``(x1, y1, x2, y2, confidenza, classe_id)`` in
        coordinate pixel del frame originale, ordinate per confidenza decrescente.
    """
    input_h, input_w = input_size
    frame_h, frame_w = frame_shape

    # Squeeze e reshape dei tensori: porta entrambi a forma 2D (N_anchor, features).
    reg = reg_raw.squeeze()
    cls = cls_raw.squeeze()

    # Normalizza il rank a 2D indipendentemente dalla forma originale del tensore.
    for arr_name, arr in (("reg", reg), ("cls", cls)):
        if arr.ndim in (3, 4):
            arr = arr.reshape(-1, arr.shape[-1])
        elif arr.ndim == 2:
            pass
        else:
            return []  # Forma non riconoscibile: abbandona.
        if arr_name == "reg":
            reg = arr
        else:
            cls = arr

    # Verifica che le dimensioni siano quelle attese per YOLOv8.
    # reg: (N, 64) = 4 lati × 16 bin DFL. cls: (N, C) con C >= 3 classi.
    if reg.shape[0] != cls.shape[0] or reg.shape[1] != 64 or cls.shape[1] < 3:
        return []

    n_anchors = reg.shape[0]
    centers_x, centers_y, stride_vals = build_centers_and_strides(input_h, input_w)

    # Verifica che il numero di anchor corrisponda alla griglia FPN attesa.
    if len(centers_x) != n_anchors:
        return []

    # Converti logit in probabilità per la testa di classificazione.
    cls_prob = sigmoid(cls) if (float(np.min(cls)) < -0.01 or float(np.max(cls)) > 1.01) else cls

    # Pre-filtro top-K: considera solo gli anchor con punteggio più alto.
    # Riduce il lavoro della softmax DFL (operazione più costosa).
    if 0 < topk_anchors < n_anchors:
        topk_anchors = max(int(topk_anchors), int(max_dets))
        scores_all = np.max(cls_prob, axis=1)
        # argpartition è O(n) invece di argsort O(n log n): più veloce per n grande.
        idx = np.argpartition(scores_all, -topk_anchors)[-topk_anchors:]
        idx = idx[np.argsort(scores_all[idx])[::-1]]
        cls_prob    = cls_prob[idx]
        reg         = reg[idx]
        centers_x   = centers_x[idx]
        centers_y   = centers_y[idx]
        stride_vals = stride_vals[idx]
        n_anchors   = len(idx)

    # Decodifica DFL:
    # 1. Reshape reg da (N, 64) a (N, 4, 16) → 4 distribuzioni da 16 bin.
    reg = reg.reshape(n_anchors, 4, 16)
    # 2. Softmax su ogni distribuzione → pesi normalizzati.
    dfl_prob = softmax(reg, axis=2)
    # 3. Valore atteso di ogni distribuzione = distanza in unità di grid cell.
    dists = np.sum(dfl_prob * DFL_BINS[np.newaxis, np.newaxis, :], axis=2)

    # Converti distanze (in unità di stride) in coordinate assolute dell'input.
    x1 = centers_x - dists[:, 0] * stride_vals   # Bordo sinistro.
    y1 = centers_y - dists[:, 1] * stride_vals   # Bordo superiore.
    x2 = centers_x + dists[:, 2] * stride_vals   # Bordo destro.
    y2 = centers_y + dists[:, 3] * stride_vals   # Bordo inferiore.

    # Classe e punteggio per ogni anchor.
    cls_ids = np.argmax(cls_prob, axis=1).astype(np.int32)
    scores  = cls_prob[np.arange(n_anchors), cls_ids].astype(np.float32)

    # Inverti la trasformazione letterbox: da spazio input → spazio frame originale.
    boxes = np.column_stack([x1, y1, x2, y2]).astype(np.float32)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - lb.pad_x) / lb.scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - lb.pad_y) / lb.scale
    # Clipping per garantire che i box siano dentro i bordi del frame.
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, frame_w - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, frame_h - 1)

    # Filtra per confidenza minima e area minima.
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    valid = (scores >= conf_thr) & (areas >= min_area)
    if not valid.any():
        return []

    boxes, scores, cls_ids = boxes[valid], scores[valid], cls_ids[valid]

    # NMS separato per ogni classe (evita che batterie sopprimano buchi sovrapposti).
    results: list[tuple[float, float, float, float, float, int]] = []
    for class_id in np.unique(cls_ids):
        idxs = np.where(cls_ids == class_id)[0]
        keep = nms(boxes[idxs], scores[idxs], iou_thr)
        for k in keep:
            i = idxs[k]
            results.append((
                float(boxes[i, 0]), float(boxes[i, 1]),
                float(boxes[i, 2]), float(boxes[i, 3]),
                float(scores[i]),   int(cls_ids[i]),
            ))

    # Ordina per confidenza decrescente e applica il limite massimo.
    results.sort(key=lambda d: d[4], reverse=True)
    return results[:max_dets]


def decode_outputs(
    outputs: dict[str, np.ndarray],
    lb: LetterboxInfo,
    input_size: tuple[int, int],
    frame_shape: tuple[int, int],
    conf_thr: float,
    iou_thr: float,
    min_area: float,
    max_dets: int,
    point_box_size: float,
    decode_topk: int,
) -> list[tuple[float, float, float, float, float, int]]:
    """Decoder unificato che gestisce diversi formati di output Hailo/YOLO.

    Tenta prima il percorso DFL nativo (tensori reg e cls separati).
    Se fallisce, usa un decoder euristico che gestisce:

    - ``cols=6``: ``[x1, y1, x2, y2, confidenza, classe_id]`` (formato diretto)
    - ``cols≥7``: ``[x1, y1, x2, y2, obj_score, prob_classe_0, prob_classe_1, ...]``
    - ``cols=5``: ``[x1, y1, x2, y2, confidenza]`` (una sola classe)
    - ``cols=3``: ``[cx, cy, confidenza]`` (output a punto, espanso in box piccolo)

    Gestisce automaticamente:
    - Coordinate normalizzate [0, 1] vs. pixel assoluti.
    - Formato centro (cx, cy, w, h) vs. angoli (x1, y1, x2, y2).
    - Inversione del letterbox solo quando necessario.

    Args:
        outputs:        Dict nome_tensore → array NumPy dall'pipeline Hailo.
        lb:             Info letterbox da :func:`letterbox`.
        input_size:     ``(altezza, larghezza)`` dell'input del modello.
        frame_shape:    ``(altezza, larghezza)`` del frame originale.
        conf_thr:       Confidenza minima.
        iou_thr:        Soglia NMS.
        min_area:       Area minima box (pixel²).
        max_dets:       Massimo rilevamenti restituiti.
        point_box_size: Lato del box sintetico per output a punto.
        decode_topk:    Pre-filtro top-K anchor per il percorso DFL (0 = disabilitato).

    Returns:
        Lista di ``(x1, y1, x2, y2, confidenza, classe_id)`` in pixel del frame originale.
    """
    input_h, input_w = input_size
    frame_h, frame_w = frame_shape

    # -----------------------------------------------------------------------
    # Percorso nativo DFL: cerca tensori con forma (..., 64) e (..., 3).
    # -----------------------------------------------------------------------
    reg_key = cls_key = None
    for key, value in outputs.items():
        arr = np.asarray(value)
        if arr.ndim >= 2:
            last_dim = arr.shape[-1]
            if last_dim == 64:   # Testa di regressione DFL (4 lati × 16 bin).
                reg_key = key
            elif last_dim == 3:  # Testa di classificazione (3 classi: holes, battery, tray).
                cls_key = key

    if reg_key is not None and cls_key is not None:
        # Entrambi i tensori trovati: usa il decoder DFL ottimizzato.
        decoded = decode_dfl_outputs(
            reg_raw=np.asarray(outputs[reg_key]),
            cls_raw=np.asarray(outputs[cls_key]),
            lb=lb,
            input_size=input_size,
            frame_shape=frame_shape,
            conf_thr=conf_thr,
            iou_thr=iou_thr,
            min_area=min_area,
            max_dets=max_dets,
            topk_anchors=decode_topk,
        )
        if decoded:
            return decoded  # Decoder DFL riuscito: restituisce i risultati.

    # -----------------------------------------------------------------------
    # Decoder fallback euristico: analizza il formato di ogni tensore.
    # -----------------------------------------------------------------------
    all_boxes: list[np.ndarray]  = []
    all_scores: list[np.ndarray] = []
    all_cls: list[np.ndarray]    = []

    for key_idx, key in enumerate(outputs.keys()):
        out = outputs[key].squeeze()
        if out.ndim == 0:
            continue  # Tensore scalare: non è rilevante.
        if out.ndim == 3 and out.shape[0] == 1:
            out = out[0]   # Rimuovi la dimensione batch se presente.
        if out.ndim == 1:
            out = out.reshape(1, -1)  # Tensore 1D → 2D (1 rilevamento).
        if out.ndim < 2:
            continue

        # Alcuni export YOLO traspongono (C, N) invece di (N, C): correg.
        if out.ndim == 2 and out.shape[0] in (4, 5, 6, 7, 8, 84, 85) and out.shape[1] > out.shape[0]:
            out = out.T  # Trasponi per ottenere (N, C).

        rows = out.reshape(-1, out.shape[-1])
        cols = rows.shape[1]
        is_center_format = False  # Flag: le coordinate sono in formato cx,cy,w,h?

        if cols >= 6 and float(np.mean(np.abs(rows[:, 5] - np.round(rows[:, 5])) < 1e-3)) > 0.8:
            # Formato: [x1, y1, x2, y2, score, class_id]
            # La colonna 5 ha valori interi → è un class_id.
            boxes   = rows[:, :4].astype(np.float32)
            scores  = rows[:, 4].astype(np.float32)
            cls_ids = rows[:, 5].astype(np.int32)
            # Controlla se il formato è cx,cy,w,h (molti box con x2 <= x1).
            invalid_ratio = float(np.mean((boxes[:, 2] <= boxes[:, 0]) | (boxes[:, 3] <= boxes[:, 1])))
            if invalid_ratio > 0.3:
                is_center_format = True

        elif cols >= 7:
            # Formato: [x1, y1, x2, y2, obj_score, prob_class_0, prob_class_1, ...]
            boxes = rows[:, :4].astype(np.float32)
            tail  = rows[:, 4:].astype(np.float32)
            invalid_ratio = float(np.mean((boxes[:, 2] <= boxes[:, 0]) | (boxes[:, 3] <= boxes[:, 1])))
            if invalid_ratio > 0.3:
                is_center_format = True
            if tail.shape[1] >= 2:
                obj = to_prob(tail[:, 0])
                cls_scores = to_prob(tail[:, 1:])
                best_cls = np.argmax(cls_scores, axis=1)
                best_cls_score = cls_scores[np.arange(cls_scores.shape[0]), best_cls]
                # Usa il massimo tra punteggio diretto e obj × classe (entrambi i formati).
                scores  = np.maximum(best_cls_score, obj * best_cls_score)
                cls_ids = best_cls.astype(np.int32)
            else:
                scores  = to_prob(tail[:, 0])
                cls_ids = np.full(rows.shape[0], key_idx, dtype=np.int32)

        elif cols == 5:
            # Formato: [x1, y1, x2, y2, score] (una sola classe per tensore).
            boxes   = rows[:, :4].astype(np.float32)
            scores  = to_prob(rows[:, 4].astype(np.float32))
            cls_ids = np.full(rows.shape[0], key_idx, dtype=np.int32)
            invalid_ratio = float(np.mean((boxes[:, 2] <= boxes[:, 0]) | (boxes[:, 3] <= boxes[:, 1])))
            if invalid_ratio > 0.3:
                is_center_format = True

        elif cols == 3:
            # Formato: [cx, cy, score] — output a punto.
            # Crea un box artificiale piccolo attorno al punto rilevato.
            x      = rows[:, 0].astype(np.float32)
            y      = rows[:, 1].astype(np.float32)
            scores = rows[:, 2].astype(np.float32)
            half   = max(4.0, point_box_size * 0.5)
            boxes  = np.column_stack([x - half, y - half, x + half, y + half]).astype(np.float32)
            cls_ids = np.full(rows.shape[0], key_idx, dtype=np.int32)

        else:
            continue  # Formato non riconoscibile: salta questo tensore.

        # Coordinate normalizzate [0, 1] → coordinate assolute nello spazio input.
        if boxes.size > 0:
            bmax = float(np.nanmax(boxes))
            bmin = float(np.nanmin(boxes))
            if bmax <= 1.5 and bmin >= -0.25:
                # Le coordinate sembrano normalizzate: moltiplica per la dimensione input.
                boxes[:, [0, 2]] *= float(input_w)
                boxes[:, [1, 3]] *= float(input_h)

        # Formato centro (cx, cy, w, h) → angoli (x1, y1, x2, y2).
        if is_center_format:
            cx, cy = boxes[:, 0].copy(), boxes[:, 1].copy()
            bw, bh = boxes[:, 2].copy(), boxes[:, 3].copy()
            boxes[:, 0] = cx - bw * 0.5
            boxes[:, 1] = cy - bh * 0.5
            boxes[:, 2] = cx + bw * 0.5
            boxes[:, 3] = cy + bh * 0.5

        # Inversione letterbox solo quando le coordinate sono nello spazio input
        # (non già nello spazio del frame originale).
        if boxes.size > 0:
            in_input_like = (
                float(np.nanmax(boxes[:, [0, 2]])) <= input_w * 1.2
                and float(np.nanmax(boxes[:, [1, 3]])) <= input_h * 1.2
            )
            in_frame_like = (
                float(np.nanmax(boxes[:, [0, 2]])) <= frame_w * 1.2
                and float(np.nanmax(boxes[:, [1, 3]])) <= frame_h * 1.2
            )
            if in_input_like and not in_frame_like:
                # Coordinate nello spazio input: inverti il letterbox.
                boxes[:, [0, 2]] = (boxes[:, [0, 2]] - lb.pad_x) / lb.scale
                boxes[:, [1, 3]] = (boxes[:, [1, 3]] - lb.pad_y) / lb.scale

        all_boxes.append(boxes)
        all_scores.append(scores)
        all_cls.append(cls_ids)

    if not all_boxes:
        return []  # Nessun tensore decodificabile trovato.

    # Concatena tutti i risultati dei vari tensori.
    boxes   = np.concatenate(all_boxes,  axis=0)
    scores  = np.concatenate(all_scores, axis=0)
    cls_ids = np.concatenate(all_cls,    axis=0)

    # Clipping al bordo del frame e filtraggio finale.
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, frame_w - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, frame_h - 1)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    valid = (scores >= conf_thr) & (areas >= min_area)
    if not valid.any():
        return []

    boxes, scores, cls_ids = boxes[valid], scores[valid], cls_ids[valid]

    # Ordina per confidenza e applica NMS globale.
    order = np.argsort(-scores)
    boxes, scores, cls_ids = boxes[order], scores[order], cls_ids[order]
    keep = nms(boxes, scores, iou_thr)[:max_dets]

    return [
        (float(boxes[i, 0]), float(boxes[i, 1]),
         float(boxes[i, 2]), float(boxes[i, 3]),
         float(scores[i]),   int(cls_ids[i]))
        for i in keep
    ]
