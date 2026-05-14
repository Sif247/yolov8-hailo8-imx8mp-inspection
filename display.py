# -*- coding: utf-8 -*-
"""
display.py — Rendering dell'Interfaccia Grafica e HUD
======================================================
Tutte le funzioni di disegno che compongono l'output visivo scritto
sul display o sullo stream UDP. Ogni funzione modifica direttamente
l'array NumPy del frame BGR (operazione in-place via OpenCV).

Sistema di coordinate
---------------------
Tutte le coordinate sono in pixel del frame ORIGINALE (piena risoluzione
della camera, tipicamente 1280×720), PRIMA di qualsiasi riduzione per la
finestra di anteprima. Il ridimensionamento per finestre più piccole viene
applicato una sola volta nel loop principale DOPO tutto il disegno.

Scalatura dell'interfaccia
--------------------------
Le dimensioni di testo, linee e pannelli vengono scalate in modo adattivo
in base alla larghezza del frame usando il fattore::

    s = larghezza_frame / 1280.0

Questo garantisce che l'interfaccia abbia le stesse proporzioni visive
indipendentemente dalla risoluzione della camera (640×480, 1280×720, ecc.).

Palette dei colori
------------------
Tutti i colori sono importati da ``config.py`` in formato BGR (Blue, Green, Red),
come richiesto da OpenCV. Per cambiare il tema visivo, modifica solo la
sezione UI nella configurazione.
"""

from __future__ import annotations

import cv2
import numpy as np

# Importa la palette UI centralizzata da config.py.
from config import (
    MAX_OCCUPIED_SLOTS,
    UI_ACCENT, UI_ALERT, UI_BG, UI_OK, UI_PANEL,
    UI_SUBTEXT, UI_TEXT, UI_WARN,
)


# ===========================================================================
# PRIMITIVE GRAFICHE DI BASE
# ===========================================================================

def draw_alpha_rect(
    frame: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Disegna un rettangolo riempito semi-trasparente su ``frame`` (in-place).

    La trasparenza viene ottenuta con un blending lineare tra il colore
    di riempimento e i pixel del frame sottostante:
        pixel_risultato = alpha × colore + (1-alpha) × pixel_originale

    Questa è la funzione base usata da tutti i pannelli, badge e banner.

    Args:
        frame: Immagine BGR su cui disegnare.
        p1:    Angolo in alto a sinistra ``(x, y)``.
        p2:    Angolo in basso a destra ``(x, y)``.
        color: Colore di riempimento ``(B, G, R)``.
        alpha: Opacità del riempimento ``[0, 1]``.
               ``0`` = completamente trasparente (invisibile),
               ``1`` = completamente opaco (solido).
    """
    x1, y1 = p1
    x2, y2 = p2
    # Clamping per non uscire dai bordi del frame (evita crash su crop errati).
    x1 = max(0, min(frame.shape[1] - 1, x1))
    y1 = max(0, min(frame.shape[0] - 1, y1))
    x2 = max(0, min(frame.shape[1], x2))
    y2 = max(0, min(frame.shape[0], y2))
    if x2 <= x1 or y2 <= y1:
        return  # Rettangolo degenere (dimensione zero): non disegnare.

    # Estrai la ROI del frame, crea il rettangolo colorato, blenda in-place.
    roi   = frame[y1:y2, x1:x2]
    blend = np.full_like(roi, color)
    cv2.addWeighted(blend, alpha, roi, 1.0 - alpha, 0, dst=roi)


# ===========================================================================
# BOUNDING BOX DEI RILEVAMENTI
# ===========================================================================

def draw_styled_box(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    label: str = "",
) -> None:
    """Disegna un bounding box di rilevamento con accenti angolari a L.

    Lo stile è ispirato alle interfacce HMI industriali per visione artificiale:
    - Rettangolo sottile nel colore della classe.
    - Quattro accenti a L agli angoli (più spessi del rettangolo principale)
      per rendere il box visibile anche su sfondi complessi.
    - Badge semi-trasparente opzionale con il nome della classe, posizionato
      sopra il bordo superiore del box.

    Le dimensioni si adattano alla risoluzione del frame tramite il fattore ``s``.

    Args:
        frame: Immagine BGR su cui disegnare.
        box:   Bounding box ``(x1, y1, x2, y2)`` in pixel.
        color: Colore del box e degli accenti ``(B, G, R)``.
        label: Testo del badge. Stringa vuota = nessun badge.
    """
    x1, y1, x2, y2 = box
    # Fattore di scala: garantisce proporzioni coerenti a diverse risoluzioni.
    s      = frame.shape[1] / 1280.0
    lt     = max(1, int(2 * s))   # Spessore del rettangolo principale.
    acc    = max(1, int(3 * s))   # Spessore degli accenti angolari (più spesso).
    # Lunghezza dell'accento a L: almeno 8px, al massimo il 20% del lato più corto.
    corner = max(int(8 * s), int(min(x2 - x1, y2 - y1) * 0.20))

    # Rettangolo principale (bordo sottile).
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, lt)

    # Accenti a L ai quattro angoli del box.
    # Angolo in alto a sinistra.
    cv2.line(frame, (x1, y1), (x1 + corner, y1), color, acc)
    cv2.line(frame, (x1, y1), (x1, y1 + corner), color, acc)
    # Angolo in alto a destra.
    cv2.line(frame, (x2, y1), (x2 - corner, y1), color, acc)
    cv2.line(frame, (x2, y1), (x2, y1 + corner), color, acc)
    # Angolo in basso a sinistra.
    cv2.line(frame, (x1, y2), (x1 + corner, y2), color, acc)
    cv2.line(frame, (x1, y2), (x1, y2 - corner), color, acc)
    # Angolo in basso a destra.
    cv2.line(frame, (x2, y2), (x2 - corner, y2), color, acc)
    cv2.line(frame, (x2, y2), (x2, y2 - corner), color, acc)

    # Badge con l'etichetta della classe (sopra il bordo superiore del box).
    if label:
        # Calcola la larghezza del badge in base alla lunghezza del testo.
        label_w = max(int(120 * s), int((11 * len(label) + 18) * s))
        label_h = int(24 * s)
        # Posiziona il badge sopra il box; se il box è a bordo frame, rimane dentro.
        ly = max(0, y1 - label_h - int(4 * s))
        # Sfondo semi-trasparente del badge nel colore della classe.
        draw_alpha_rect(frame, (x1, ly), (x1 + label_w, ly + label_h), color, 0.75)
        # Testo bianco per massimo contrasto su qualsiasi colore di sfondo.
        cv2.putText(
            frame, label,
            (x1 + int(8 * s), ly + int(17 * s)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52 * s,
            (255, 255, 255), max(1, int(2 * s)),
        )


# ===========================================================================
# PANNELLO HUD COMPLETO (KPI + DIAGNOSTICA)
# ===========================================================================

def draw_hud(
    frame: np.ndarray,
    fps: float,
    infer_ms: float,
    cpu_usage: float,
    npu_usage: float,
    counts: dict[int, int],
    unknown_count: int,
    discarded_holes: int,
    class_ids_seen: set[int],
) -> None:
    """Disegna il pannello HUD completo con KPI e diagnostica su ``frame`` (in-place).

    Il pannello è composto da tre elementi distinti:

    **Barra superiore** (intera larghezza):
      Titolo applicazione, FPS corrente, tempo di inferenza,
      e un badge colorato (verde/arancione) che indica lo stato
      di latenza dell'NPU.

    **Pannello sinistro — KPI Overview**:
      - Numero di batterie rilevate.
      - Numero di buchi rilevati.
      - Numero di vassoi rilevati.
      - Totale slot occupati (batterie + buchi).
      Ogni voce ha un pallino colorato che corrisponde al colore della classe.

    **Pannello destro — Diagnostica**:
      - Buchi scartati dal filtro slot-cap (MAX_OCCUPIED_SLOTS).
      - Rilevamenti di classe sconosciuta.
      - Set di ID classe visti dall'avvio.
      - Percentuale di utilizzo CPU (se psutil disponibile).
      - Percentuale stimata di utilizzo NPU.

    Args:
        frame:          Immagine BGR su cui disegnare.
        fps:            Frame rate corrente (frame/secondo).
        infer_ms:       Latenza dell'ultima inferenza in millisecondi.
        cpu_usage:      Utilizzo CPU percentuale (valore negativo = non disponibile).
        npu_usage:      Utilizzo NPU stimato in percentuale.
        counts:         Dizionario classe_id → conteggio rilevamenti.
        unknown_count:  Numero di rilevamenti di classe non mappata.
        discarded_holes: Buchi rimossi dal filtro sul limite di slot.
        class_ids_seen: Set di tutti gli ID classe osservati dall'avvio.
    """
    h, w = frame.shape[:2]
    s    = w / 1280.0                    # Fattore di scala per la risoluzione corrente.
    t2   = max(1, int(2 * s))            # Spessore testo base.
    total_occupied = counts[0] + counts[1]   # Totale slot occupati (buchi + batterie).

    # --- Barra di comando superiore (titolo + FPS + latenza) ---
    draw_alpha_rect(frame, (int(10*s), int(10*s)), (w - int(10*s), int(70*s)), UI_BG, 0.72)
    cv2.putText(frame, "VISION CONTROL // HAILO EDGE",
                (int(24*s), int(40*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.86*s, UI_TEXT, t2)
    cv2.putText(frame, f"FPS {fps:4.1f}   |   INFER {infer_ms:5.1f} ms",
                (int(24*s), int(62*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.58*s, UI_SUBTEXT, t2)

    # Badge stato latenza: verde se < 12ms (NPU idle o veloce), arancione altrimenti.
    status_color = UI_OK if infer_ms < 12 else UI_WARN
    draw_alpha_rect(frame, (w - int(240*s), int(20*s)), (w - int(24*s), int(56*s)), status_color, 0.35)
    cv2.putText(frame, "LIVE ANALYSIS",
                (w - int(225*s), int(44*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.58*s, UI_TEXT, t2)

    # --- Pannello sinistro: KPI Overview ---
    px1, py1 = int(12*s), int(86*s)
    px2, py2 = int(380*s), int(320*s)
    draw_alpha_rect(frame, (px1, py1), (px2, py2), UI_PANEL, 0.78)
    cv2.rectangle(frame, (px1, py1), (px2, py2), (70, 78, 92), 1)  # Bordo sottile.
    cv2.putText(frame, "KPI OVERVIEW",
                (px1 + int(14*s), py1 + int(28*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.63*s, UI_ACCENT, t2)

    # Metriche principali: ogni voce ha pallino colorato + testo.
    metriche = [
        ("BATTERIE",   counts[1],      (0, 255, 0)),    # Verde = batterie.
        ("VUOTI",      counts[0],      (0, 0, 255)),    # Rosso = buchi.
        ("TRAY",       counts[2],      (0, 255, 255)),  # Giallo = vassoio.
        ("TOTALE B+V", total_occupied, UI_ACCENT),      # Ambra = totale.
    ]
    riga_y = py1 + int(56*s)
    for etichetta, valore, colore in metriche:
        # Pallino colorato come indicatore visivo della classe.
        cv2.circle(frame, (px1 + int(20*s), riga_y - int(5*s)), max(2, int(5*s)), colore, -1)
        cv2.putText(frame, f"{etichetta}: {valore}",
                    (px1 + int(34*s), riga_y), cv2.FONT_HERSHEY_SIMPLEX, 0.57*s, UI_TEXT, t2)
        riga_y += int(34*s)   # Avanza alla riga successiva.

    # --- Pannello destro: Diagnostica ---
    dx1, dy1 = w - int(430*s), int(86*s)
    dx2, dy2 = w - int(12*s),  int(286*s)
    draw_alpha_rect(frame, (dx1, dy1), (dx2, dy2), UI_PANEL, 0.78)
    cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), (70, 78, 92), 1)
    cv2.putText(frame, "DIAGNOSTICA",
                (dx1 + int(14*s), dy1 + int(28*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.62*s, UI_ACCENT, t2)
    # Buchi scartati perché si è raggiunto il limite MAX_OCCUPIED_SLOTS.
    cv2.putText(frame, f"Vuoti scartati cap: {discarded_holes}",
                (dx1 + int(14*s), dy1 + int(58*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, UI_TEXT, t2)
    # Rilevamenti di classe non mappata (possibili oggetti estranei non classificati).
    cv2.putText(frame, f"Unknown: {unknown_count}",
                (dx1 + int(14*s), dy1 + int(86*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, UI_TEXT, t2)
    # Classi viste: utile per debug del modello (verifica che il modello rilevi tutte le classi).
    cv2.putText(frame, f"Classi viste: {sorted(class_ids_seen)}",
                (dx1 + int(14*s), dy1 + int(114*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.52*s, UI_SUBTEXT, t2)
    # Utilizzo CPU: "N/A" se psutil non è installato.
    cpu_text = "N/A" if cpu_usage < 0 else f"{cpu_usage:5.1f}%"
    cv2.putText(frame, f"CPU usage: {cpu_text}",
                (dx1 + int(14*s), dy1 + int(142*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, UI_TEXT, t2)
    # Utilizzo NPU stimato (media mobile del rapporto infer_ms / frame_ms).
    cv2.putText(frame, f"NPU usage: {npu_usage:5.1f}%",
                (dx1 + int(14*s), dy1 + int(170*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, UI_TEXT, t2)


# ===========================================================================
# OVERLAY COMPATTO DI TELEMETRIA (sempre visibile)
# ===========================================================================

def draw_compact_stats(frame: np.ndarray, fps: float, infer_ms: float) -> None:
    """Disegna un piccolo badge FPS + latenza inferenza nell'angolo in alto a sinistra.

    Questo overlay leggero è sempre mostrato (anche quando SHOW_DASHBOARD_HUD=False)
    per dare agli operatori un rapido colpo d'occhio sulle prestazioni del sistema.
    Può essere disabilitato solo con --stats-overlay-off da riga di comando.

    Args:
        frame:    Immagine BGR su cui disegnare.
        fps:      Frame rate corrente.
        infer_ms: Latenza dell'ultima inferenza NPU in millisecondi.
    """
    s      = frame.shape[1] / 1280.0
    t2     = max(1, int(2 * s))
    bx, by = 12, 12
    box_w  = int(250 * s)
    box_h  = int(56 * s)

    # Sfondo semi-trasparente del badge.
    draw_alpha_rect(frame, (bx, by), (bx + box_w, by + box_h), UI_BG, 0.70)
    # Bordo sottile per separare visivamente il badge dalla scena.
    cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), (70, 78, 92), 1)
    # Riga 1: FPS con allineamento a destra del numero.
    cv2.putText(frame, f"FPS: {fps:5.1f}",
                (bx + int(12*s), by + int(23*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.58*s, UI_TEXT, t2)
    # Riga 2: tempo di inferenza in millisecondi.
    cv2.putText(frame, f"INFER: {infer_ms:5.1f} ms",
                (bx + int(12*s), by + int(45*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.56*s, UI_SUBTEXT, t2)


# ===========================================================================
# INDICATORI VISIVI DI ALLARME
# ===========================================================================

def draw_alarm_banner(frame: np.ndarray, testo: str) -> None:
    """Disegna un banner di allarme ad alto contrasto nella parte superiore del frame.

    Il banner è progettato per essere visibile anche su scene complesse:
    - Sfondo semi-trasparente nel colore di allarme (rosso-blu intenso).
    - Testo bianco grande e grassetto.
    - Posizionato sotto la barra superiore per non sovrapporsi alle info FPS.

    Args:
        frame: Immagine BGR su cui disegnare.
        testo: Messaggio di allarme da visualizzare.
    """
    w = frame.shape[1]
    s = w / 1280.0
    # Sfondo rosso-blu semi-trasparente del banner.
    draw_alpha_rect(frame, (int(20*s), int(88*s)), (w - int(20*s), int(148*s)), UI_ALERT, 0.70)
    # Testo bianco in grassetto per massima leggibilità.
    cv2.putText(frame, testo,
                (int(36*s), int(126*s)), cv2.FONT_HERSHEY_SIMPLEX,
                0.90*s, (255, 255, 255), max(1, int(3*s)))


def draw_alert_frame_border(
    frame: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 8,
) -> None:
    """Disegna un bordo colorato attorno all'intero frame per segnalare uno stato di allerta.

    Questo bordo perimetrale è immediatamente visibile anche con la visione
    periferica, senza dover guardare i pannelli HUD. Usato in due modi:
    - Bordo spesso (10px) durante l'allarme attivo → ``UI_ALERT`` (rosso-blu).
    - Bordo sottile (4px) durante lo stato "pending" → indicazione preventiva.

    Args:
        frame:     Immagine BGR su cui disegnare.
        color:     Colore del bordo ``(B, G, R)``.
        thickness: Spessore di riferimento a 1280px; viene scalato proporzionalmente.
    """
    h, w = frame.shape[:2]
    s    = w / 1280.0
    # Il rettangolo viene disegnato leggermente dentro il bordo del frame
    # per garantire che sia completamente visibile.
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, max(2, int(thickness * s)))


def draw_alarm_dashboard(
    frame: np.ndarray,
    alarm_enabled: bool,
    alarm_visible: bool,
    consecutive_hits: int,
    required_hits: int,
    foreign_count: int,
    motion_ratio: float,
    last_reason: str,
    trigger_count: int,
    cooldown_remaining: float,
) -> None:
    """Disegna il pannello di stato dedicato al sistema di allarme (in basso a sinistra).

    Questo pannello è separato dal KPI HUD e mostra informazioni specifiche
    sul sistema di rilevamento intrusioni. Utile durante la fase di tuning
    dei parametri di allarme.

    Il pannello cambia colore in base allo stato:
    - Grigio scuro → DISABLED (allarme disabilitato da riga di comando).
    - Grigio scuro → ARMED (armato, in attesa di intrusioni).
    - Rosso-blu → ALARM (allarme attivo in corso).

    Informazioni mostrate:
    - Stato corrente (DISABLED / ARMED / ALARM).
    - Motivo dell'ultimo cambio di stato.
    - Contatore hit consecutivi / soglia necessaria.
    - Numero di oggetti estranei rilevati nel vassoio.
    - Rapporto pixel di foreground dal rilevatore di movimento.
    - Numero totale di allarmi scattati in questa sessione.
    - Secondi rimanenti al termine del cooldown.

    Args:
        frame:              Immagine BGR su cui disegnare.
        alarm_enabled:      Se il sottosistema di allarme è attivo.
        alarm_visible:      Se l'allarme sta scattando in questo momento.
        consecutive_hits:   Streak corrente di frame con evento intrusione.
        required_hits:      Streak necessaria per far scattare l'allarme.
        foreign_count:      Oggetti estranei rilevati nel vassoio.
        motion_ratio:       Rapporto pixel foreground dal rilevatore di movimento.
        last_reason:        Motivo leggibile dell'ultimo cambio di stato.
        trigger_count:      Totale allarmi scattati in questa sessione.
        cooldown_remaining: Secondi rimanenti nel cooldown post-allarme.
    """
    h, w = frame.shape[:2]
    s    = w / 1280.0
    t2   = max(1, int(2 * s))
    # Posizione: angolo in basso a sinistra del frame.
    x1, y1 = int(18*s), h - int(206*s)
    x2, y2 = int(460*s), h - int(18*s)

    # Il pannello diventa rosso-blu durante l'allarme attivo.
    panel_color = UI_ALERT if alarm_visible else UI_PANEL
    draw_alpha_rect(frame, (x1, y1), (x2, y2), panel_color, 0.78)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 100, 120), 1)   # Bordo sottile.

    # Determina il testo e il colore dello stato corrente.
    if not alarm_enabled:
        testo_stato, colore_stato = "DISABLED", UI_SUBTEXT
    elif alarm_visible:
        testo_stato, colore_stato = "ALARM", UI_ALERT
    else:
        testo_stato, colore_stato = "ARMED", UI_OK

    # Titolo del pannello.
    cv2.putText(frame, "ALARM DASHBOARD",
                (x1 + int(14*s), y1 + int(28*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.66*s, UI_ACCENT, t2)
    # Stato corrente con colore adattivo.
    cv2.putText(frame, f"STATE: {testo_stato}",
                (x1 + int(14*s), y1 + int(56*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.66*s, colore_stato, t2)
    # Motivo dell'ultimo cambio di stato.
    cv2.putText(frame, f"Reason: {last_reason}",
                (x1 + int(14*s), y1 + int(82*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, UI_TEXT, t2)
    # Contatore hit: mostra progresso verso lo scatto dell'allarme.
    cv2.putText(frame, f"Hits: {consecutive_hits}/{required_hits}",
                (x1 + int(14*s), y1 + int(108*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, UI_TEXT, t2)
    # Oggetti estranei attualmente rilevati nel vassoio.
    cv2.putText(frame, f"Unknown in tray: {foreign_count}",
                (x1 + int(14*s), y1 + int(134*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, UI_TEXT, t2)
    # Rapporto pixel di movimento: 0.000 = nessun movimento, >0.075 = intrusione.
    cv2.putText(frame, f"Motion ratio: {motion_ratio:.3f}",
                (x1 + int(14*s), y1 + int(160*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, UI_TEXT, t2)
    # Statistiche colonna destra.
    cv2.putText(frame, f"Triggers: {trigger_count}",
                (x1 + int(240*s), y1 + int(134*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, UI_TEXT, t2)
    cv2.putText(frame, f"Cooldown: {cooldown_remaining:.1f}s",
                (x1 + int(240*s), y1 + int(160*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, UI_TEXT, t2)
