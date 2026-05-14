# -*- coding: utf-8 -*-
"""
buzzer.py — Driver GPIO per il Cicalino di Allarme
=====================================================
Controlla un cicalino attivo collegato a una linea GPIO dell'i.MX8M Plus
tramite lo strumento da riga di comando ``gpioset`` della libreria libgpiod.

Come funziona il cicalino
--------------------------
Un cicalino "attivo" emette un suono quando viene alimentato: è sufficiente
portare il pin GPIO al livello logico corretto (alto o basso a seconda del
circuito). La classe gestisce due modalità di pilotaggio:

- **Hold** (``_start_hold``): lancia un processo ``gpioset -m wait`` che
  mantiene la linea asserita finché non viene terminato. È la modalità usata
  per l'allarme continuo: non blocca il thread principale.
- **One-shot** (``_gpioset_once``): esegue ``gpioset`` una volta sola e
  ritorna subito. Usato per de-asserire la linea dopo l'hold.

Schema circuito tipico
----------------------
    i.MX8MP GPIO pin ──── Resistore 330Ω ──── Base NPN (es. 2N2222)
                          Collettore NPN ──── Cicalino (+) ──── 3.3V
                          Emettitore NPN ──── GND

Trovare chip e linea per un pin
--------------------------------
    Eseguire sulla board::

        gpiofind IO23   # es. restituisce "gpiochip2 23"
        gpiofind IO12   # es. restituisce "gpiochip2 12"

    Se gpiofind non trova il pin per nome, usare ``gpiodetect`` e poi
    ``gpioinfo gpiochipN`` per cercare manualmente la riga corrispondente.

Utilizzo tipico
---------------
    # IO23 sul connettore → gpiochip1, linea 1  ("GPIO23 / SD1_CMD")
    buzzer = GpioBuzzer(chip="gpiochip1", line=1, active_high=True)
    # IO12 sul connettore → gpiochip4, linea 2  ("GPIO12 / PWM4")
    # buzzer = GpioBuzzer(chip="gpiochip4", line=2, active_high=True)

    buzzer.set_alarm_state(True)    # Accende il cicalino
    buzzer.set_alarm_state(False)   # Spegne il cicalino
    buzzer.pulse(0.3)               # Beep breve da 300ms
    buzzer.close()                  # Rilascia il GPIO prima di uscire

    # Se il buzzer è active-low (suona quando il pin è BASSO):
    buzzer = GpioBuzzer(chip="gpiochip1", line=1, active_high=False)
"""

from __future__ import annotations

import subprocess
import time


class GpioBuzzer:
    """Controlla un cicalino tramite ``gpioset`` (libgpiod).

    La classe incapsula tutta la gestione del processo figlio gpioset,
    garantendo che la linea GPIO venga sempre de-asserita correttamente
    anche in caso di eccezioni o uscita del programma.

    Args:
        chip:        Nome del chip GPIO come riportato da ``gpiodetect``
                     (es. ``"gpiochip1"``).
        line:        Indice della linea GPIO su quel chip.
        active_high: Se ``True``, portare la linea ALTO accende il cicalino.
                     Se ``False``, portare la linea BASSO accende il cicalino
                     (logica invertita, circuito open-drain).
    """

    def __init__(self, chip: str, line: int, active_high: bool = True) -> None:
        self.chip        = chip
        self.line        = int(line)
        self.active_high = bool(active_high)
        # Processo figlio gpioset in modalità hold (None se non attivo).
        self._hold_proc: subprocess.Popen | None = None
        # Stato logico corrente del cicalino (True = acceso).
        self._state_on = False
        # Forza subito il pin allo stato OFF per evitare che il cicalino
        # suoni al momento del collegamento (pin fluttuante o pull-up hardware).
        try:
            self._gpioset_once(False)
        except OSError:
            pass  # Se il chip/linea non esiste ancora, fallisce in silenzio.

    # -----------------------------------------------------------------------
    # Metodi privati di supporto
    # -----------------------------------------------------------------------

    def _line_level(self, logical_on: bool) -> int:
        """Converte lo stato logico (on/off) nel livello fisico del GPIO (0 o 1).

        Gestisce la logica invertita per i circuiti active-low.
        """
        if self.active_high:
            return 1 if logical_on else 0
        # Logica invertita: GND attiva, VCC disattiva.
        return 0 if logical_on else 1

    def _stop_hold_process(self) -> None:
        """Termina il processo gpioset in modalità hold, se in esecuzione.

        Prova prima con SIGTERM, poi con SIGKILL se il processo non risponde
        entro 250ms. Questo garantisce che il GPIO non rimanga asserito
        all'infinito in caso di crash del processo principale.
        """
        if self._hold_proc is None:
            return  # Nessun processo da terminare.
        if self._hold_proc.poll() is None:
            # Il processo è ancora in esecuzione: terminarlo.
            self._hold_proc.terminate()
            try:
                self._hold_proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                # Non ha risposto a SIGTERM: ucciderlo con SIGKILL.
                self._hold_proc.kill()
                self._hold_proc.wait(timeout=0.25)
        self._hold_proc = None

    def _gpioset_once(self, logical_on: bool) -> None:
        """Porta la linea GPIO al livello richiesto con una singola chiamata gpioset.

        Questo comando NON mantiene la linea asserita: è adatto solo per
        de-asserire (spegnere) dopo un hold, non per tenere acceso il cicalino.

        Raises:
            OSError: Se gpioset restituisce un codice di errore (mapping errato,
                     permessi insufficienti, chip/linea non esistenti).
        """
        level = self._line_level(logical_on)
        risultato = subprocess.run(
            ["gpioset", self.chip, f"{self.line}={level}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if risultato.returncode != 0:
            # Raccoglie il messaggio di errore da stderr o stdout.
            errore = (risultato.stderr or risultato.stdout or "errore sconosciuto").strip()
            raise OSError(
                f"gpioset fallito ({self.chip} linea {self.line}={level}): {errore}"
            )

    def _start_hold(self) -> None:
        """Lancia un processo gpioset che mantiene la linea asserita fino alla terminazione.

        Il processo viene avviato con ``-m wait``: rimane in esecuzione e
        mantiene la linea GPIO finché non viene terminato dal codice Python.
        Una breve attesa (50ms) verifica che il processo non sia uscito
        immediatamente (errore di configurazione GPIO).

        Raises:
            OSError: Se gpioset esce immediatamente (conflitto pin, chip/linea
                     errati, pinmux non configurato correttamente).
        """
        livello_on = self._line_level(True)
        processo = subprocess.Popen(
            ["gpioset", "-m", "wait", self.chip, f"{self.line}={livello_on}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Breve attesa per permettere a gpioset di inizializzarsi.
        # Se esce subito, c'è un problema hardware o di configurazione.
        time.sleep(0.05)
        if processo.poll() is not None:
            # Il processo è già terminato: leggi il messaggio di errore.
            testo_stderr = (processo.stderr.read() or "").strip() if processo.stderr else ""
            testo_stdout = (processo.stdout.read() or "").strip() if processo.stdout else ""
            errore = testo_stderr or testo_stdout or f"codice uscita={processo.returncode}"
            raise OSError(
                f"gpioset hold fallito ({self.chip} linea {self.line}): {errore}\n"
                f"Verificare: pinmux configurato? permessi /dev/gpiochip*? chip e linea corretti?"
            )
        self._hold_proc = processo

    # -----------------------------------------------------------------------
    # API pubblica
    # -----------------------------------------------------------------------

    def set_alarm_state(self, attivo: bool) -> None:
        """Imposta lo stato del cicalino su attivo (on) o inattivo (off).

        Chiamare questo metodo ripetutamente con lo stesso stato è sicuro
        e non fa nulla (idempotente): ideale per essere invocato a ogni frame
        del loop video senza overhead.

        Args:
            attivo: ``True`` per accendere il cicalino, ``False`` per spegnerlo.
        """
        # Se lo stato non cambia, non fare nulla (ottimizzazione).
        if attivo == self._state_on:
            return

        if attivo:
            # Spegni l'eventuale hold precedente, poi avvia uno nuovo.
            self._stop_hold_process()
            self._start_hold()
            self._state_on = True
        else:
            # Termina il processo hold e de-asserisci la linea esplicitamente.
            self._stop_hold_process()
            self._gpioset_once(False)
            self._state_on = False

    def pulse(self, secondi: float = 0.25) -> None:
        """Emette un breve beep bloccante della durata specificata.

        Il thread chiamante viene bloccato per ``secondi`` (minimo 20ms).
        Usato tipicamente per il test all'avvio (--buzzer-self-test).

        Args:
            secondi: Durata del beep in secondi. Valori molto bassi (<0.02s)
                     vengono portati a 20ms per garantire l'udibilità.
        """
        self._start_hold()
        self._state_on = True
        # Attendere la durata del beep (minimo 20ms per garantire udibilità).
        time.sleep(max(0.02, float(secondi)))
        # Terminare il hold e de-asserire la linea.
        self._stop_hold_process()
        self._gpioset_once(False)
        self._state_on = False

    def close(self) -> None:
        """De-asserisci il GPIO e rilascia tutte le risorse.

        FONDAMENTALE: chiamare sempre questo metodo in un blocco ``finally``
        prima che il processo termini, altrimenti il cicalino potrebbe
        rimanere acceso indefinitamente.

        Esempio::

            try:
                buzzer = GpioBuzzer("gpiochip1", 8)
                # ... codice applicativo ...
            finally:
                buzzer.close()
        """
        # Prima termina il processo hold (se attivo).
        self._stop_hold_process()
        # Poi de-asserisci esplicitamente la linea via one-shot.
        # Ignora eventuali errori: il GPIO potrebbe essere già libero.
        try:
            self._gpioset_once(False)
        except OSError:
            pass
        self._state_on = False
