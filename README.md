# Adattamento di PatchCore Ottimizzato per il Rilevamento di Anomalie su piste aeroportuali: Analisi delle performance dal Few-Shot al Pseudo-Many-Shot

## Indice
- [Introduzione](#introduzione)
- [Ambiente di esecuzione](#ambiente-di-esecuzione)
- [Installazione ed esecuzione](#installazione-ed-esecuzione)
- [Struttura del dataset](#struttura-del-dataset)
- [Struttura del codice](#struttura-del-codice)
- [Esempio di output](#esempio-di-output)
- [Sostenibilità](#sostenibilità)
- [Autori](#autori)
- [Citazioni](#citazioni)


## Introduzione

Questa repository contiene l’adattamento dell’algoritmo **PatchCore ottimizzato** per il rilevamento di Foreign Object Debris (**FOD**) su piste aeroportuali in regime few‑shot e pseudo‑many‑shot (da 1 a 20 immagini).

## Ambiente di esecuzione

Per l’esecuzione del progetto è stato utilizzato un container Docker con una GPU NVIDIA RTX A6000 con 48GB di VRAM.

## Installazione ed esecuzione

Estrarre il codice nella propria home directory e spostarsi nella directory del progetto:
```
cd ~/patchcore-few-shot/
```
(Opzionale, ma consigliato) Creare un ambiente virtuale con Python 3.8; è possibile utilizzare pyenv o un altro gestore di ambienti Python.

Installare le dipendenze in modalità editable:
```
pip install -e .
```

Gli esperimenti descritti nella relazione possono essere riprodotti eseguendo lo script bash *run_shot_study_airport_coreset_augmentations.sh* presente nella directory ```experiments```.

## Struttura del dataset

Per garantire il corretto caricamento dei dati, organizzare le immagini secondo la seguente gerarchia:
```
patchcore-few-shot/
└── datasets/
    └── airport/
        └── runway/
            ├── train/
            │   └── good              # Campioni normali per k-shot training (IIT dataset)
            │
            ├── test/
            │   ├── good              # Campioni normali per test (IIT dataset)
            │   └── anomaly           # Immagini con FOD (FOD-A dataset)
            │
            └── ground_truth/
                └── anomaly           # Maschere dei FOD generate con SAM2

```

## Struttura del codice

```
patchcore-few-shot/
├── experiments        # Script bash per riprodurre gli esperimenti della relazione
│
├── requirements       # Dipendenze dei pacchetti Python
│
├── scripts            # Script Python utilizzato negli esperimenti
│
└── src                # Codice sorgente principale
```

## Esempio di output

**Anomaly:**

![Anomaly](risultati_number_transformations_8_coreset_ratio_12544/images/10shot/0/runway/anomaly/019668.jpg
)

**Good:**

![Good](risultati_number_transformations_8_coreset_ratio_12544/images/10shot/0/runway/good/imgRAW_2025_10_22_19_39_40_933.jpg)

## Sostenibilità 

Monitoraggio tramite **CodeCarbon** (emissioni stimate: 0.085 kg di CO₂).

## Autori

* Andrea Scalzi

* Marco Senzamici

* Valentina Santi

Progetto sviluppato per il corso di **Computer Vision & Deep Learning** dell'Università Politecnica delle Marche.

## Citazioni

Il progetto si basa sul paper *Optimizing PatchCore for Few/Many‑Shot Anomaly Detection* e sulla relativa repository ufficiale: https://github.com/scortexio/patchcore-few-shot
```
@misc{santos2023optimizing,
      title={Optimizing PatchCore for Few/many-shot Anomaly Detection}, 
      author={João Santos and Triet Tran and Oliver Rippel},
      year={2023},
      eprint={2307.10792},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```
