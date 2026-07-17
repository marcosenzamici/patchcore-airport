#!/bin/bash

BASE_SRC="/app/patchcore-few-shot/results/patchcore/airport/run.2026-07-09_21-27-38/images"
BASE_DST="/app/risultati/patchcore/airport/run.2026-07-09_21-27-38/images"

for SHOT in 1shot 5shot 10shot 15shot 20shot; do
  for i in {0..4}; do

    # Cartelle sorgente
    SRC_RUNWAY="$BASE_SRC/$SHOT/0/runway"
    SRC_ANOMALY="$SRC_RUNWAY/anomaly"
    SRC_GOOD="$SRC_RUNWAY/good"

    # Cartelle destinazione
    DST_RUNWAY="$BASE_DST/$SHOT/$i/runway"
    DST_ANOMALY="$DST_RUNWAY/anomaly"
    DST_GOOD="$DST_RUNWAY/good"

    # Creazione cartelle
    mkdir -p "$DST_RUNWAY"
    mkdir -p "$DST_ANOMALY"
    mkdir -p "$DST_GOOD"

    # Copia ROC e AUPR
    cp "$SRC_RUNWAY/image_ROC.png" "$DST_RUNWAY/"
    cp "$SRC_RUNWAY/pixel_AUPR.png" "$DST_RUNWAY/"

    # Copia 5 immagini casuali da anomaly
    find "$SRC_ANOMALY" -type f | shuf -n 5 | while read FILE; do
      cp "$FILE" "$DST_ANOMALY/"
    done

    # Copia 5 immagini casuali da good
    find "$SRC_GOOD" -type f | shuf -n 5 | while read FILE; do
      cp "$FILE" "$DST_GOOD/"
    done

  done
done


