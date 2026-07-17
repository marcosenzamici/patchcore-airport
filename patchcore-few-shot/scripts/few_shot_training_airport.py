"""Anomalib Training Script.

This script reads the name of the model or config file from command
line, train/test the anomaly model to get quantitative and qualitative
results.
"""

# Copyright (C) 2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import gc
import logging
import os
import random
import shutil
import tempfile
import warnings
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Union

import albumentations as A
import pandas as pd
import torch
from omegaconf import DictConfig, ListConfig
from pytorch_lightning import Trainer, seed_everything

from anomalib.config import get_configurable_parameters
from anomalib.data import get_datamodule
from anomalib.data.augmentation import Transformer
from anomalib.data.utils.download import download_and_extract
from anomalib.models import get_model
from anomalib.utils.callbacks import ModelCheckpoint, get_callbacks
from anomalib.utils.callbacks.visualizer import ImageVisualizerCallback, MetricVisualizerCallback
from anomalib.utils.loggers import configure_logger, get_experiment_logger
from anomalib.utils.metrics.saver import create_and_save_boxplots
import torch
torch.set_float32_matmul_precision('medium') # o 'high'

from torchinfo import summary #import per avere la tabella con le info sul modello

import matplotlib.pyplot as plt
from codecarbon import EmissionsTracker

tracker = EmissionsTracker()
tracker.start()

logger = logging.getLogger("anomalib")
HOME_DIR = os.path.expanduser("~")

# Definizione tabella come model.summary()
def format_keras_style_table(model_stats) -> str:
    """Trasforma i metadati estratti da torchinfo in una tabella formattata."""
    header = f"| {'Layer (type)':<40} | {'Output Shape':<22} | {'Param #':<10} | {'Connected to':<20} |"
    separator = f"|{'-'*42}|{'-'*24}|{'-'*12}|{'-'*22}|"
    lines = [separator, header, separator]
    for idx, layer in enumerate(model_stats.summary_list):
        class_name = layer.class_name
        layer_name = f"{class_name.lower()}_{idx} ({class_name})"
        # Output shape
        output_shape = str(layer.output_size) if hasattr(layer, "output_size") and layer.output_size else "multiple"
        # Parametri
        params = f"{layer.num_params:,}" if hasattr(layer, "num_params") and layer.num_params > 0 else "0"
        # Connessioni (Layer da/a cui è collegato)
        connected = str(layer.connected_to) if hasattr(layer, "connected_to") and layer.connected_to else "--"
        lines.append(f"| {layer_name:<40} | {output_shape:<22} | {params:<10} | {connected:<20} |")
    lines.append(separator)
    # Metadati finali
    lines.append(f"\nTotal params: {model_stats.total_params:,}")
    lines.append(f"Trainable params: {model_stats.trainable_params:,}")
    lines.append(f"Non-trainable params: {model_stats.total_params - model_stats.trainable_params:,}")
    return "\n".join(lines)


def train_step(
    config: Union[DictConfig, ListConfig],
    number_transforms: Union[int, None],
    augmentation_transforms: Union[A.Compose, None],
    output_metrics: list,
    k_shot: int,
    run: int,
    category: str,
):
    if bool(number_transforms) is not bool(augmentation_transforms):
        raise ValueError(
            f"number_transforms={number_transforms} and augmentation_transforms={augmentation_transforms}, "
            f"both variables must both None or both not None together."
        )

    # create path to save images and predictions as well as metric curves
    image_save_path = config.project.path + f"/images/{k_shot}shot/{run}/{category}/"
    config.visualization.image_save_path = image_save_path
    # re-set category
    config.dataset.category = category
    logger.info(f"Doing category: {config.dataset.category}")

    if config.dataset.name == "visa":
        config.dataset.format = "visa"
    elif config.dataset.name == "mvtec":
        config.dataset.format = "mvtec"
    elif config.dataset.name == "airport":
        config.dataset.format = "airport"   
    else:
        raise ValueError(f"Dataset {config.dataset.name} not supported")
    
    # ==============================================================================
    # MODIFICA del codice per risolvere il problema di mancato salvataggio delle metriche
    # ==============================================================================
    # Spostamento del calcolo delle metriche sulla CPU per liberare la VRAM della GPU
    config.trainer.move_metrics_to_cpu = False
    
    
    #Riduzione della dimensione dell'immagine a 448x448
    config.dataset.image_size = [448, 448]
    config.model.input_size = [448, 448]

    
    # ==============================================================================

    # === NUOVA MODIFICA: Sincronizza il file config.yaml su disco con la memoria ===
    from omegaconf import OmegaConf
    Path(config.project.path).mkdir(parents=True, exist_ok=True)
    (Path(config.project.path) / "config.yaml").write_text(OmegaConf.to_yaml(config))
    #==============================================================================

    datamodule = get_datamodule(config)
    # download dataset if it doesn't exist
    datamodule.prepare_data()
    datamodule.setup()

    sampling_indexes = random.sample(range(len(datamodule.train_data)), k=k_shot)

    datamodule.train_data.subsample(sampling_indexes, inplace=True)

    if config.project.augment:
        assert number_transforms is not None
        directory_augmented_images = tempfile.mkdtemp()
        datamodule.train_data.augment_train_set(
            directory_augmented_images, augmentation_transforms, number_transforms=number_transforms
        )
        assert len(datamodule.train_data) == len(sampling_indexes) * (number_transforms + 1)

    logger.info(f"Training on {len(datamodule.train_data)} examples")
    logger.info(datamodule.train_data._samples)

    model = get_model(config)
    experiment_logger = get_experiment_logger(config)
    callbacks = get_callbacks(config)
    # remove image saving callback, since we don't have ground-truths during submission
    #callbacks_to_remove = [ImageVisualizerCallback, MetricVisualizerCallback, ModelCheckpoint]
    #callbacks = [
    #    callback
    #    for callback in callbacks
    #    if not any(isinstance(callback, cb_remove) for cb_remove in callbacks_to_remove)
    #]

    # force disable intermediate checkpointing
    #config.trainer.enable_checkpointing = False
    config.trainer.precision = 32
    trainer = Trainer(**config.trainer, logger=experiment_logger, callbacks=callbacks)
    logger.info("Training the model.")

    #MODIFICA
    torch.cuda.empty_cache()
    gc.collect()
    trainer.fit(model=model, datamodule=datamodule)
    #===========================
    # Modifiche per avere la tabella riportante le caratteristiche del modello
    # ==========================
    # Path della cartella 
    run_folder_path = Path(image_save_path)
    summary_file_path = run_folder_path / "model_layers_summary.txt"

    if not summary_file_path.exists():
        try:
            # Forza la creazione della cartella su disco prima di scriverci dentro
            run_folder_path.mkdir(parents=True, exist_ok=True)
            
            height, width = config.dataset.image_size[0], config.dataset.image_size[1]
            
            # Generazione della struttura grezza stile summary
            model_stats = summary(
                model, 
                input_size=(1, 3, height, width),
                depth=4,
                verbose=0  
            )
            
            # Trasformazione dei dati nella tabella in stile Keras 
            keras_table = format_keras_style_table(model_stats)
            
            # Salvataggio della tabella in file .txt
            with open(summary_file_path, "w", encoding="utf-8") as f:
                f.write(keras_table)
                
            logger.info(f"Tabella della struttura del modello salvata in: {summary_file_path}")
        except Exception as e:
            logger.warning(f"Impossibile generare o salvare il summary dettagliato: {e}")
    # ================================
    onnx_file_path = run_folder_path / "model.onnx"
    if not onnx_file_path.exists():
        try:
            height, width = config.dataset.image_size[0], config.dataset.image_size[1]
            # Creazione dummy input corretto sullo stesso device del modello
            dummy_input = torch.randn(1, 3, height, width, device=model.device)
            model.eval()  # Mette temporaneamente il modello in eval per l'export
            torch.onnx.export(
                model,
                dummy_input,
                str(onnx_file_path),  # Path convertito in stringa
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output']
            )
            model.train()  # Ripristina la modalità train
            logger.info(f"Modello ONNX salvato con successo in: {onnx_file_path}")
        except Exception as e:
            logger.warning(f"Impossibile esportare il modello in formato ONNX: {e}")
    trainer.test(model=model, datamodule=datamodule)
    torch.cuda.empty_cache()
    gc.collect()

    # metrics is a list of dictionaries
    metrics = {k: v.item() for k, v in trainer.logged_metrics.items()}

    # save metrics and weights information
    metrics_and_model_dict = {
        "k_shot": k_shot,
        "run": run,
        "category": category,
    }
    metrics_and_model_dict.update(metrics)
    output_metrics.append(metrics_and_model_dict)

    # remove temporary file with augmented images
    if config.project.augment:
        shutil.rmtree(directory_augmented_images)

    # save an intermediate result
    pd.DataFrame(output_metrics).to_csv(Path(config.project.path) / "metrics_and_weights.csv")


def get_args(raw_args=None) -> Namespace:
    """Get command line arguments.

    Returns:
        Namespace: List of arguments.
    """
    parser = ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="patchcore",
        help="Name of the algorithm to train/test",
    )
    parser.add_argument("--dataset", type=str, default="visa", help="Dataset to do the training on")
    parser.add_argument(
        "--config",
        type=str,
        required=False,
        help="Path to a model config file",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="wide_resnet50_2",
        help="The backbone of the AD algorithm/model",
    )
    parser.add_argument(
        "--backbone-config",
        type=str,
        default="src/anomalib/config/backbone_config.yaml",
        help="Path to a list of backbone configuration file",
    )
    parser.add_argument("--runs", type=int, default=5, help="Number of random runs to sample from")
    parser.add_argument(
        "--k-shots",
        type=int,
        nargs="+",
    )
    parser.add_argument(
        "--augment",
        type=bool,
        default=False,
        help="Whether to augment the train set with augmentations defined on the config",
    )
    parser.add_argument(
        "--number-transforms",
        type=int,
        nargs="+",
        help="Number of transforms per k-shot",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        nargs="+",
        help="Eval/Test batch size per k-shot",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="List of input image size",
    )
    parser.add_argument(
        "--coreset-ratio",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="<DEBUG, INFO, WARNING, ERROR>",
    )
    args = parser.parse_args(raw_args)

    return args


def train(raw_args=None):
    """Train an anomaly classification or segmentation model based on a provided configuration file."""
    args = get_args(raw_args)
    configure_logger(level=args.log_level)

    if args.log_level == "ERROR":
        warnings.filterwarnings("ignore")

    # If one batch_size value is provided, apply this Eval/Test batch_size for all k_shots
    if len(args.batch_size) == 1:
        args.batch_size = args.batch_size * len(args.k_shots)
    assert len(args.k_shots) == len(args.batch_size)
    print(args.batch_size)

    # If one number_transforms value is provided, apply same number of transforms for all k_shots
    if args.augment:
        if len(args.number_transforms) == 1:
            args.number_transforms = args.number_transforms * len(args.k_shots)
    else:
        args.number_transforms = [None] * len(args.k_shots)

    assert len(args.k_shots) == len(args.number_transforms)
    print(args.number_transforms)

    transformer = Transformer(args.dataset)
    all_indexes = [idx for idx in range(len(transformer.transforms))]

    
    #===========================
    # Modifica inserita per seed
    # ==========================
    config = get_configurable_parameters(
        model_name=args.model,
        dataset=args.dataset,
        config_path=args.config,
        backbone=args.backbone,
        backbone_config_path=args.backbone_config,
        k_shots=args.k_shots,
        runs=args.runs,
        augment=args.augment,
        number_transforms=args.number_transforms,
        batch_size=args.batch_size,
        image_size=args.image_size,
        coreset_ratio=args.coreset_ratio,
    )

    # Seed fisso
    config.project.seed = 1
    seed_everything(config.project.seed, workers=True)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    #===========================

    augmentation_transforms = None
    if args.augment:
        augmentation_transforms = transformer.get_transforms_with_index(list_index=all_indexes)
        A.save(augmentation_transforms, Path(config.project.path) / "augmentations.json")

    if config.dataset.name == "mvtec":
        from anomalib.data.mvtec import MVTEC_CATEGORIES
        categories = MVTEC_CATEGORIES
    elif config.dataset.name == "visa":
        from anomalib.data.visa import VISA_CATEGORIES
        categories = VISA_CATEGORIES
    elif config.dataset.name == "airport":
        from anomalib.data.airport import AIRPORT_CATEGORIES
        categories = AIRPORT_CATEGORIES
    
    else:
        raise ValueError("Only mvtec and VisA are supported for now") 

    output_metrics = []

    # images have .jpg extension, but masks are pngs
    config.dataset.extensions = [".JPG", ".png"]

    # default_image_size = config.
    for k_shot, batch_size, nb_transforms in zip(
        config.project.k_shots, config.project.batch_size, config.project.number_transforms
    ):
        config.dataset.eval_batch_size = batch_size
        config.dataset.test_batch_size = batch_size
        for run in range(args.runs):
            for category in categories:
                print("\n\n")
                print(f"k-shot: {k_shot}")
                print(f"run: {run}")
                print(f"category: {category}")
                print("\n\n")
                train_step(
                    config=config,
                    number_transforms=nb_transforms,
                    augmentation_transforms=augmentation_transforms,
                    output_metrics=output_metrics,
                    k_shot=k_shot,
                    run=run,
                    category=category,
                )
                gc.collect()  # cleans unused memory, required to avoid OOM with GPU
                torch.cuda.empty_cache()

    plots_output_path = Path(config.project.path) / "plots/"
    plots_output_path.mkdir(parents=True, exist_ok=True)
    create_and_save_boxplots(pd.DataFrame(output_metrics), plots_output_path)

    #grafico
    df_temp = pd.DataFrame(output_metrics)
    
    # Identifica dinamicamente la colonna corretta della metrica
    if "image_AUROC" in df_temp.columns:
        metric_col = "image_AUROC"
    else:
        metric_col = [c for c in df_temp.columns if "AUROC" in c or "F1" in c][0]

    # Unisce K-Shot e Score nella stessa tabella per evitare disallineamenti geometrici
    df_grouped = df_temp.groupby("k_shot")[metric_col].mean().reset_index()

    plt.figure()
    plt.title('Anomalib Performance (Few-Shot Study)')
    
    # Plotta leggendo X e Y direttamente dalle colonne accoppiate del DataFrame
    plt.plot(df_grouped["k_shot"], df_grouped[metric_col], label=metric_col, marker="o", color="blue")
    
    plt.xlabel('K-Shots')
    plt.ylabel('Mean Score')
    
    # Ottimizzazioni grafiche per la leggibilità dei punti
    plt.xticks(df_grouped["k_shot"]) 
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    
    # Salvataggio sicuro nella cartella dei plot
    plots_output_path = Path(config.project.path) / "plots/"
    plots_output_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(plots_output_path / "simple_trend.png")
    plt.close()


if __name__ == "__main__":
    train()

emissions = tracker.stop()
print(f"Emissions: {emissions} kg CO₂")