

# Copyright (C) 2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence


import albumentations as A
from pandas import DataFrame

from anomalib.data.base import AnomalibDataModule, AnomalibDataset
from anomalib.data.task_type import TaskType
from anomalib.data.utils import (
    DownloadInfo,
    InputNormalizationMethod,
    Split,
    TestSplitMode,
    ValSplitMode,
    download_and_extract,
    get_transforms,
)

logger = logging.getLogger(__name__)


IMG_EXTENSIONS = [".png", ".PNG", ".jpg", ".JPG"]


AIRPORT_CATEGORIES = [
    "runway",
]


def make_airport_dataset(
    root: str | Path, split: str | Split | None = None, extensions: Sequence[str] | None = None
) -> DataFrame:
    """Create Airport AD samples by parsing the Airport AD data file structure.

    The files are expected to follow the structure:
        path/to/dataset/split/category/image_filename.jpg
        path/to/dataset/ground_truth/category/filename.png

    This function creates a dataframe to store the parsed information based on the following format:
    |---|---------------|-------|---------|---------------|---------------------------------------|-------------|
    |   | path          | split | label   | image_path    | mask_path                             | label_index |
    |---|---------------|-------|---------|---------------|---------------------------------------|-------------|
    | 0 | datasets/name |  test |  defect |  filename.png | ground_truth/defect/filename_mask.png | 1           |
    |---|---------------|-------|---------|---------------|---------------------------------------|-------------|

    Args:
        path (Path): Path to dataset
        split (str | Split | None, optional): Dataset split (ie., either train or test). Defaults to None.
        split_ratio (float, optional): Ratio to split normal training images and add to the
            test set in case test set doesn't contain any normal images.
            Defaults to 0.1.
        seed (int, optional): Random seed to ensure reproducibility when splitting. Defaults to 0.
        create_validation_set (bool, optional): Boolean to create a validation set from the test set.
            Airport AD dataset does not contain a validation set. Those wanting to create a validation set
            could set this flag to ``True``.

    Examples:
        The following example shows how to get training samples from Airport AD runway category:

        >>> root = Path('./airport')
        >>> category = 'runway'
        >>> path = root / category
        >>> path
        PosixPath('airport/runway')

        >>> samples = make_mvtec_dataset(path, split='train', split_ratio=0.1, seed=0)
        >>> samples.head()
           path         split label image_path                           mask_path                   label_index
        0  airport/runway train good airport/runway/train/good/105.png airport/runway/ground_truth/good/105_mask.png 0
        1  airport/runway train good airport/runway/train/good/017.png airport/runway/ground_truth/good/017_mask.png 0
        2  airport/runway train good airport/runway/train/good/137.png airport/runway/ground_truth/good/137_mask.png 0
        3  airport/runway train good airport/runway/train/good/152.png airport/runway/ground_truth/good/152_mask.png 0
        4  airport/runway train good airport/runway/train/good/109.png airport/runway/ground_truth/good/109_mask.png 0

    Returns:
        DataFrame: an output dataframe containing the samples of the dataset.
    """
    if extensions is None:
        extensions = IMG_EXTENSIONS

    root = Path(root)
    samples_list = [(str(root),) + f.parts[-3:] for f in root.glob(r"**/*") if f.suffix in extensions]
    if not samples_list:
        raise RuntimeError(f"Found 0 images in {root}")

    samples = DataFrame(samples_list, columns=["path", "split", "label", "image_path"])

    # Modify image_path column by converting to absolute path
    samples["image_path"] = samples.path + "/" + samples.split + "/" + samples.label + "/" + samples.image_path

    # Create label index for normal (0) and anomalous (1) images.
    samples.loc[(samples.label == "good"), "label_index"] = 0
    samples.loc[(samples.label != "good"), "label_index"] = 1
    samples.label_index = samples.label_index.astype(int)

    #modifica necessaria rispetto ad MVTEC per usare solo le immagini di cui abbiamo una buona maschera

    # separate masks from samples
    mask_samples = samples[samples.split == "ground_truth"].copy()
    #mask_samples = samples.loc[samples.split == "ground_truth"].sort_values(by="image_path", ignore_index=True)
    samples = samples[samples.split != "ground_truth"].copy()
    #samples = samples[samples.split != "ground_truth"].sort_values(by="image_path", ignore_index=True)

    #creazione colonna temporanea con il solo nome del file per effettuare il match
    samples["filename_stem"] = samples["image_path"].apply(lambda x: Path(x).stem)

    if not mask_samples.empty:
        #mask_samples["filename_stem"] = mask_samples["image_path"].apply(lambda x: Path(x).stem)
        mask_samples["filename_stem"] = mask_samples["image_path"].apply(lambda x: Path(x).stem.replace("_mask", ""))

        # Creiamo un set contenente tutti i nomi delle maschere realmente esistenti
        existing_masks = set(mask_samples["filename_stem"])
        # Creiamo un dizionario che mappa: nome_file -> percorso_della_maschera
        mask_dict = dict(zip(mask_samples["filename_stem"], mask_samples["image_path"]))

        # Identifichiamo le immagini di test difettose (label_index == 1) che NON hanno una maschera
        to_drop = samples[(samples.split == "test") & (samples.label_index == 1) & (~samples["filename_stem"].isin(existing_masks))]
        
        if not to_drop.empty:
            logger.warning(f"Rimossi {len(to_drop)} campioni anomali di test perché privi di maschera in ground_truth.")
            # Escludiamo dal dataset le immagini senza maschera
            samples = samples.drop(to_drop.index)

        # Assegniamo la maschera corretta solo alle immagini rimaste
        def assign_mask(row):
            if row["split"] == "test" and row["label_index"] == 1:
                return mask_dict.get(row["filename_stem"], "")
            return ""

        samples["mask_path"] = samples.apply(assign_mask, axis=1)

    else:
        # Se la cartella ground_truth è completamente vuota, azzeriamo il percorso maschere
        samples["mask_path"] = ""

    # Rimuoviamo la colonna temporanea dallo DataFrame finale
    samples = samples.drop(columns=["filename_stem"])
    
    # Ordiniamo i campioni rimasti
    samples = samples.sort_values(by="image_path", ignore_index=True)

    # 2. Controllo di sicurezza: ora verificherà solo le immagini rimaste (che hanno tutte la maschera)
    assert (
        samples.loc[(samples.split == "test") & (samples.label_index == 1)]
        .apply(lambda x: Path(x.image_path).stem == Path(x.mask_path).stem, axis=1)
        .all()
    ), "Errore nell'accoppiamento delle maschere rimaste."


    # fine parte modificata rispetto a MVTEC
    
    # assign mask paths to anomalous test images
    #samples["mask_path"] = ""
    #samples.loc[(samples.split == "test") & (samples.label_index == 1), "mask_path"] = mask_samples.image_path.values

    # assert that the right mask files are associated with the right test images
    """ assert (
        samples.loc[samples.label_index == 1]
        .apply(lambda x: Path(x.image_path).stem in Path(x.mask_path).stem, axis=1)
        .all()
    ), "Mismatch between anomalous images and ground truth masks. Make sure the mask files in 'ground_truth' \
              folder follow the same naming convention as the anomalous images in the dataset (e.g. image: '000.png', \
              mask: '000.png' or '000_mask.png')."
 """
    if split:
        samples = samples[samples.split == split].reset_index(drop=True)

    return samples


class AirportDataset(AnomalibDataset):
    """Airport dataset class.

    Args:
        task (TaskType): Task type, ``classification``, ``detection`` or ``segmentation``
        transform (A.Compose): Albumentations Compose object describing the transforms that are applied to the inputs.
        split (str | Split | None): Split of the dataset, usually Split.TRAIN or Split.TEST
        root (Path | str): Path to the root of the dataset
        category (str): Sub-category of the dataset, e.g. 'bottle'
    """

    def __init__(
        self,
        task: TaskType,
        transform: A.Compose,
        root: Path | str,
        category: str,
        split: str | Split | None = None,
    ) -> None:
        super().__init__(task=task, transform=transform)

        self.root_category = Path(root) / Path(category)
        self.split = split

    def _setup(self) -> None:
        self.samples = make_airport_dataset(self.root_category, split=self.split, extensions=IMG_EXTENSIONS)


class Airport(AnomalibDataModule):
    """Airport Datamodule.

    Args:
        root (Path | str): Path to the root of the dataset
        category (str): Category of the Airport dataset (e.g. "runway").
        image_size (int | tuple[int, int] | None, optional): Size of the input image.
            Defaults to None.
        center_crop (int | tuple[int, int] | None, optional): When provided, the images will be center-cropped
            to the provided dimensions.
        normalize (bool): When True, the images will be normalized to the ImageNet statistics.
        train_batch_size (int, optional): Training batch size. Defaults to 32.
        eval_batch_size (int, optional): Test batch size. Defaults to 32.
        num_workers (int, optional): Number of workers. Defaults to 8.
        task TaskType): Task type, 'classification', 'detection' or 'segmentation'
        transform_config_train (str | A.Compose | None, optional): Config for pre-processing
            during training.
            Defaults to None.
        transform_config_val (str | A.Compose | None, optional): Config for pre-processing
            during validation.
            Defaults to None.
        test_split_mode (TestSplitMode): Setting that determines how the testing subset is obtained.
        test_split_ratio (float): Fraction of images from the train set that will be reserved for testing.
        val_split_mode (ValSplitMode): Setting that determines how the validation subset is obtained.
        val_split_ratio (float): Fraction of train or test images that will be reserved for validation.
        seed (int | None, optional): Seed which may be set to a fixed value for reproducibility.
    """

    def __init__(
        self,
        root: Path | str,
        category: str,
        image_size: int | tuple[int, int] | None = None,
        center_crop: int | tuple[int, int] | None = None,
        normalization: str | InputNormalizationMethod = InputNormalizationMethod.IMAGENET,
        train_batch_size: int = 32,
        eval_batch_size: int = 32,
        num_workers: int = 8,
        task: TaskType = TaskType.SEGMENTATION,
        transform_config_train: str | A.Compose | None = None,
        transform_config_eval: str | A.Compose | None = None,
        test_split_mode: TestSplitMode = TestSplitMode.FROM_DIR,
        test_split_ratio: float = 0.2,
        val_split_mode: ValSplitMode = ValSplitMode.SAME_AS_TEST,
        val_split_ratio: float = 0.5,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            num_workers=num_workers,
            test_split_mode=test_split_mode,
            test_split_ratio=test_split_ratio,
            val_split_mode=val_split_mode,
            val_split_ratio=val_split_ratio,
            seed=seed,
        )

        self.root = Path(root)
        self.category = Path(category)

        transform_train = get_transforms(
            config=transform_config_train,
            image_size=image_size,
            center_crop=center_crop,
            normalization=InputNormalizationMethod(normalization),
        )
        transform_eval = get_transforms(
            config=transform_config_eval,
            image_size=image_size,
            center_crop=center_crop,
            normalization=InputNormalizationMethod(normalization),
        )

        self.train_data = AirportDataset(
            task=task, transform=transform_train, split=Split.TRAIN, root=root, category=category
        )
        self.test_data = AirportDataset(
            task=task, transform=transform_eval, split=Split.TEST, root=root, category=category
        )

def prepare_data(self) -> None:
    dataset_path = self.root / self.category
    if dataset_path.is_dir():
        logger.info(f"Using existing dataset at: {dataset_path}")
    else:
        raise RuntimeError(f"Dataset not found at {dataset_path}.")

