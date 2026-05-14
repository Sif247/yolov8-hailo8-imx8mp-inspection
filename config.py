# -*- coding: utf-8 -*-
"""
config.py — Configurazione Centrale di Astrial3
================================================
Questo file contiene TUTTI i parametri configurabili del sistema.
Per modificare soglie, mappature hardware o funzionalità è sufficiente
agire qui: il codice applicativo importa tutto da questo modulo senza
dover essere toccato.

Hardware di destinazione : NXP i.MX8M Plus + NPU Hailo-8
Classi del modello YOLOv8: 0 = holes (slot vuoti)
                           1 = battery (batterie inserite)
                           2 = tray (vassoio portabatterie)
"""

# ===========================================================================
# DEFINIZIONE CLASSI
# Mappatura tra ID numerico del modello e nome leggibile.
# ===========================================================================

# Nome testuale di ogni classe rilevata dal modello YOLO.
CLASS_NAMES: dict[int, str] = {
    0: "holes",      # Slot vuoti del vassoio
    1: "battery",    # Batterie presenti nel vassoio
    2: "tray",       # Il vassoio stesso (contenitore)
}

# Colori BGR (Blue, Green, Red) per i bounding box a schermo.
# OpenCV usa BGR invece di RGB, quindi attenzione all'ordine!
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 255),    # holes   → rosso puro
    1: (0, 255, 0),    # battery → verde puro
    2: (0, 255, 255),  # tray    → giallo (ciano + rosso)
}

# ===========================================================================
# SOGLIE DI CONFIDENZA
# Ogni rilevamento del modello ha un punteggio tra 0 e 1.
# Le soglie qui sotto filtrano i falsi positivi.
# AUMENTA una soglia → meno rilevamenti, più precisi.
# DIMINUISCI una soglia → più rilevamenti, possibili falsi positivi.
# ===========================================================================

# Pre-filtro grossolano applicato DENTRO al decoder DFL, PRIMA dei filtri
# per classe. Tenerlo basso evita di scartare rilevamenti deboli ma validi.
# Non alzarlo sopra MIN_CONF_HOLES o si perdono i buchi!
MIN_CONF_DECODE = 0.08

# Soglie finali applicate DOPO NMS e filtri geometrici.
# Bassa: i buchi possono essere poco illuminati o in ombra.
MIN_CONF_HOLES = 0.05
# Alta: le batterie devono essere identificate in modo inequivocabile.
MIN_CONF_BATTERY = 0.90
# Media: il vassoio è un oggetto grande e stabile, facilmente riconoscibile.
MIN_CONF_TRAY = 0.60
# Alta: per classi sconosciute/non mappate, evita il rumore di rilevamento.
MIN_CONF_UNKNOWN = 0.88

# ===========================================================================
# FILTRI GEOMETRICI
# Vincoli fisici sul vassoio e sugli slot.
# ===========================================================================

# Buchi con dimensione (in pixel) inferiore a questo valore in
# altezza O larghezza vengono scartati (probabilmente rumore o texture).
MIN_HOLE_SIZE_PX = 10

# Margine minimo fisso (pixel) che il bounding box di un buco deve mantenere
# dal bordo del vassoio. Zero = bordo esatto del tray.
MIN_HOLE_EDGE_MARGIN_PX = 0

# Margine dinamico aggiuntivo: frazione della dimensione minore del vassoio
# sommata al margine fisso. Adatta automaticamente il filtro alla dimensione
# del vassoio nell'inquadratura (vassoio piccolo = margine piccolo).
HOLE_EDGE_MARGIN_RATIO = 0.010

# Vincolo fisico assoluto: un vassoio non può contenere più di questo numero
# di oggetti (buchi + batterie). Previene conteggi assurdi per frame rumorosi.
MAX_OCCUPIED_SLOTS = 64

# ===========================================================================
# FLAG DI FUNZIONALITÀ
# Abilita / disabilita blocchi opzionali del sistema.
# ===========================================================================

# Se True, OpenCV affina il bounding box YOLO del vassoio tramite rilevamento
# dei contorni (Canny + morfologia). Più preciso ma più lento.
# DISATTIVA in condizioni di illuminazione critica (riflessi, scarsa luce).
USE_OPENCV_TRAY_SEGMENTATION = False

# Se True, mostra il pannello KPI completo (batterie, buchi, tray, CPU, NPU).
# Se False, mostra solo i bounding box dei rilevamenti → più pulito
# in ambiente produzione.
SHOW_DASHBOARD_HUD = False

# Overlay leggero sempre visibile con FPS e tempo di inferenza.
# Disattivabile da riga di comando con --stats-overlay-off.
SHOW_STATS_OVERLAY = True

# Se True, la finestra di anteprima parte in modalità schermo intero.
# Funziona con la maggior parte dei window manager Wayland e X11.
FORCE_FULLSCREEN = True

# Se True, usa la pipeline GStreamer con convertitore hardware G2D (i.MX8MP).
# Riduce drasticamente il carico CPU rispetto al software videoconvert.
USE_GST_DEFAULT = True

# ===========================================================================
# ALLARME — RILEVAMENTO OGGETTI ESTRANEI
# Parametri che controllano QUANDO scatta l'allarme e per quanto tempo.
# ===========================================================================

# Abilitazione master del sistema di allarme per oggetti estranei nel vassoio.
# Se False, il sistema rileva ma non emette alcun allarme visivo/sonoro.
ALARM_FOREIGN_ENABLED = True

# Numero di frame consecutivi con evento intrusione necessari prima
# che l'allarme scatti effettivamente. Aumenta per ridurre i falsi allarmi,
# diminuisci per una risposta più rapida.
ALARM_CONSEC_FRAMES = 4.0

# Durata in secondi del banner di allarme e del buzzer dopo lo scatto.
# Trascorso questo tempo, il sistema torna allo stato "armato".
ALARM_HOLD_SECONDS = 2.5

# Tempo minimo in secondi tra due allarmi consecutivi (anti-rimbalzo).
# Evita che un oggetto statico nel vassoio generi allarmi in raffica.
ALARM_COOLDOWN_SECONDS = 5.0

# Cartella dove vengono salvati gli snapshot JPEG del frame al momento
# dello scatto dell'allarme. Utile per audit e analisi successiva.
ALARM_SNAPSHOT_DIR = "/tmp/astrial_alarms"

# Comando shell eseguito allo scatto dell'allarme.
# Supporta i segnaposto: {ts}=timestamp Unix, {frame}=numero frame, {count}=oggetti.
# Esempio: "curl -X POST http://server/allarme?ts={ts}&n={count}"
# Lasciare vuoto per disabilitare.
ALARM_COMMAND = ""

# Se True, mostra il pannello dedicato allo stato dell'allarme (separato dal HUD KPI).
# Utile in fase di debug e tuning del sistema di rilevamento intrusioni.
ALARM_DASHBOARD_ENABLED = False

# Sopprime un rilevamento "unknown" (potenziale intrusione) se il suo IoU
# con un oggetto noto (batteria/buco) supera questa soglia.
# Evita falsi allarmi causati da rilevamenti parzialmente sovrapposti.
ALARM_UNKNOWN_OVERLAP_IOU_SUPPRESS = 0.35

# ===========================================================================
# BUZZER — USCITA GPIO (libgpiod / gpioset)
# Parametri hardware del cicalino collegato a un pin GPIO.
# ===========================================================================

# Abilita il controllo del buzzer via GPIO. Richiede libgpiod-tools installato.
BUZZER_ENABLED = True

# IO23 sul connettore della carrier board → gpiochip1 linea 1
# Verificato con: gpiofind "GPIO23 / SD1_CMD" → gpiochip1 1
BUZZER_GPIO_CHIP = "gpiochip1"   # Nome del chip GPIO (da `gpiodetect`)
BUZZER_GPIO_LINE = 1             # Indice della linea sul chip

# True  = portare la linea ALTO attiva il buzzer (logica attiva alta)
# False = portare la linea BASSO attiva il buzzer (open-drain / attiva bassa)
BUZZER_ACTIVE_HIGH = True

# ===========================================================================
# RILEVATORE DI INTRUSIONI PER MOVIMENTO
# Detector basato su sottrazione di sfondo (background subtraction) nella
# regione di interesse (ROI) del vassoio. Rileva oggetti in movimento
# anche quando non classificati dal modello YOLO.
# ===========================================================================

# Abilita il rilevatore di movimento nel vassoio.
# Complementare al rilevamento YOLO: cattura oggetti non classificati.
INTRUSION_MOTION_ENABLED = True

# ---- Soglie sulla percentuale di pixel in primo piano (foreground) ----

# Rapporto pixel di foreground per scattare la rilevazione piena di intrusione.
# 0.075 = 7.5% dei pixel della ROI sono in movimento → allarme.
INTRUSION_MOTION_MIN_RATIO = 0.075

# Rapporto pixel per entrare nello stato "pending" (pre-allarme).
# 0.020 = 2% dei pixel → sistema in allerta, visualizza i blob sospetti.
INTRUSION_MOTION_PENDING_RATIO = 0.020

# ---- Velocità di apprendimento del modello di sfondo ----
# Il modello di sfondo è una media mobile esponenziale (EMA).
# alpha alto = si adatta velocemente (rischia di assorbire un intruso).
# alpha basso = si adatta lentamente (mantiene la memoria del fondo "pulito").

# Aggiornamento normale (nessuna intrusione rilevata).
INTRUSION_MOTION_BG_ALPHA = 0.03
# Aggiornamento lento durante stato pending (possibile intrusione in corso).
INTRUSION_MOTION_BG_ALPHA_PENDING = 0.008
# Aggiornamento leggermente più veloce se lo stato pending dura a lungo.
INTRUSION_MOTION_BG_ALPHA_PENDING_FAST = 0.028
# Numero di frame consecutivi di "pending" prima di passare all'alpha veloce.
INTRUSION_MOTION_PENDING_STREAK_FOR_FAST_BG = 18

# Aggiornamento molto lento durante intrusione attiva (NON assorbire l'intruso!).
INTRUSION_MOTION_BG_ALPHA_INTRUSION = 0.004
# Aggiornamento leggermente più veloce se l'intrusione dura a lungo.
INTRUSION_MOTION_BG_ALPHA_INTRUSION_FAST = 0.020
# Frame consecutivi di intrusione prima di passare all'alpha veloce.
INTRUSION_MOTION_INTRUSION_STREAK_FOR_FAST_BG = 15

# Frame consecutivi classificati come "intrusione" necessari prima
# di alzare il flag motion_intrusion (anti-rimbalzo sul singolo frame).
INTRUSION_MOTION_ALARM_MIN_STREAK = 3

# Frame consecutivi "puliti" (senza movimento) necessari per rilasciare
# il lock sul modello di sfondo dopo un allarme.
INTRUSION_LOCK_CLEAR_REQUIRED_FRAMES = 12

# Auto-reset del modello di sfondo se l'intrusione persiste più di N secondi.
# Evita che il sistema rimanga bloccato quando un oggetto viene lasciato nel vassoio
# e fa parte della nuova configurazione normale.
INTRUSION_AUTO_RESET_AFTER_SECONDS = 9.0

# Frame di riscaldamento necessari prima che il rilevatore di movimento
# possa scattare. Durante il warm-up il modello di sfondo si stabilizza.
INTRUSION_MOTION_WARMUP_FRAMES = 12

# Soglia sulla differenza assoluta dei pixel (absdiff) per generare la maschera
# di foreground. Valore più alto = meno sensibile a piccole variazioni di luce.
INTRUSION_MOTION_DIFF_THRESHOLD = 38

# ---- Filtri sui blob (macchie di foreground rilevate) ----
# I blob vengono filtrati per dimensione per eliminare il rumore.

# Area minima di un blob (rapporto sull'area della ROI) per essere considerato.
# Blob troppo piccoli sono probabilmente rumore del sensore.
INTRUSION_MOTION_BLOB_MIN_AREA_RATIO = 0.0025

# Area minima di un blob per far scattare lo stato "pending".
INTRUSION_MOTION_PENDING_MIN_BLOB_RATIO = 0.0050

# Un singolo blob grande questo quanto è sufficiente da solo per scattare
# l'intrusione, anche se il rapporto totale di pixel è basso.
INTRUSION_MOTION_LARGE_BLOB_RATIO = 0.015

# Blob attaccati al bordo della ROI e più piccoli di questo rapporto vengono
# ignorati: sono quasi sempre artefatti del jitter del vassoio o riflessi.
INTRUSION_MOTION_EDGE_BLOB_KEEP_RATIO = 0.007

# ---- Risoluzione della ROI interna ----
# Il vassoio viene ridimensionato a questa risoluzione prima dell'analisi
# di movimento. Più basso = più veloce, ma meno dettaglio.
INTRUSION_MOTION_ROI_W = 320   # Larghezza della ROI in pixel
INTRUSION_MOTION_ROI_H = 180   # Altezza della ROI in pixel

# ---- Stabilità del vassoio ----
# Prima di attivare il rilevatore di movimento, il vassoio deve essere
# "stabile" (fermo) per un certo numero di frame consecutivi.

# IoU minimo tra due bounding box del vassoio in frame successivi
# per considerare il vassoio "stabile" (non si sta muovendo).
INTRUSION_MOTION_STABLE_TRAY_IOU = 0.92

# Frame consecutivi con IoU >= sopra necessari per considerare il vassoio stabile.
INTRUSION_MOTION_STABLE_REQUIRED_FRAMES = 5

# Pixel di guardia: i blob che toccano il bordo della ROI entro questo margine
# vengono soppressi (artefatti da variazioni del bounding box del vassoio).
INTRUSION_MOTION_EDGE_GUARD_PX = 8

# Salto di luminanza globale (differenza media pixel) che indica un cambio
# di illuminazione ambientale invece di un movimento reale. Quando supera
# questa soglia, il sistema aggiorna lo sfondo rapidamente e NON scatta allarme.
INTRUSION_MOTION_LUMA_JUMP = 18.0

# Secondi di grazia all'avvio del programma durante i quali il rilevatore
# di movimento rimane inattivo. Permette al modello di sfondo di stabilizzarsi.
INTRUSION_STARTUP_GRACE_SECONDS = 3.0

# ===========================================================================
# PALETTE COLORI INTERFACCIA (formato BGR per OpenCV)
# Tutti i colori dell'interfaccia grafica sono centralizzati qui.
# Per cambiare il tema visivo modifica solo questa sezione.
# ===========================================================================

UI_BG      = (14,  18,  24)    # Sfondo scuro dei pannelli (quasi nero)
UI_PANEL   = (26,  32,  42)    # Riempimento pannelli (grigio scuro bluastro)
UI_TEXT    = (232, 238, 248)   # Testo principale (bianco caldo)
UI_SUBTEXT = (166, 178, 196)   # Testo secondario / attenuato (grigio chiaro)
UI_ACCENT  = (255, 200, 60)    # Accenti e titoli (ambra / giallo caldo)
UI_OK      = (70,  220, 140)   # Stato OK / nominale (verde)
UI_WARN    = (40,  170, 255)   # Avviso (arancione-blu)
UI_ALERT   = (70,  90,  255)   # Allarme / emergenza (rosso-blu intenso)
