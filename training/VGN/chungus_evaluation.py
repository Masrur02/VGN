#!/usr/bin/env python3

import os
import sys
import json
import cv2
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# PATH SETUP
# ============================================================

#CUR_DIR = os.path.dirname(os.path.abspath(__file__))
#sys.path.insert(0, CUR_DIR)


VGN_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(VGN_DIR)
)

from .trainer import TravLiteTrainer

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

# ============================================================
# EXPERIMENT CONFIG
# ============================================================

EXPERIMENT_NAME = "rugd_to_chungus_sim"

# ------------------------------------------------------------
# CHUNGUS REAL DATA
# ------------------------------------------------------------

CHUNGUS_ROOT = "/home/soicroot/Downloads/test/CHUNGUS"

IMAGE_FOLDER = os.path.join(
    CHUNGUS_ROOT,
    "offline/data/sim/images"
)

CSV_PATH = os.path.join(
    CHUNGUS_ROOT,
    "offline/data/sim/val_sim_combined.csv"
)


# ------------------------------------------------------------
# VGN CONFIG
# ------------------------------------------------------------

BASE_CONFIG = os.path.join(
    VGN_DIR,
    "config",
    "base.yaml"
)

EXP_CONFIG = os.path.join(
    VGN_DIR,
    "config",
    "exp",
    "rugd2rugd.yaml"
)

CHECKPOINT = (
    "/home/soicroot/Downloads/test/VGN/work_dirs/vgn_latest_rugd.pth"
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

OUTPUT_ROOT = os.path.join(
    PROJECT_ROOT ,
    "evaluation_results",
    EXPERIMENT_NAME
)

NPY_DIR = os.path.join(
    OUTPUT_ROOT,
    "predictions_npy"
)

VIS_DIR = os.path.join(
    OUTPUT_ROOT,
    "predictions_vis"
)

os.makedirs(NPY_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)


# ------------------------------------------------------------
# HDR THRESHOLDS
# ------------------------------------------------------------

THRESHOLDS = [
    0.1,
    0.25,
    0.5
]


# ============================================================
# NORMALIZATION
# ============================================================

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


# ============================================================
# IMAGE PREPROCESS
# ============================================================

def fast_preprocess(img_rgb):

    img = cv2.resize(
        img_rgb,
        (224, 224),
        interpolation=cv2.INTER_LINEAR
    )

    img = img.astype(np.float32) / 255.0

    img = (img - MEAN) / STD

    img = np.transpose(
        img,
        (2, 0, 1)
    )

    tensor = torch.from_numpy(
        img
    ).unsqueeze(0)

    return tensor


# ============================================================
# LOAD VGN
# ============================================================

def load_vgn():

    print("\n========================================")
    print("Loading VGN")
    print("========================================")

    trainer = TravLiteTrainer(
        BASE_CONFIG,
        exp_cfg_path=EXP_CONFIG
    )

    device = trainer.device

    print("Device:", device)

    ckpt = torch.load(
        CHECKPOINT,
        map_location=device
    )

    trainer.trav_head.load_state_dict(
        ckpt["trav_head"]
    )

    trainer.semantic_module.load_state_dict(
        ckpt["semantic_module"]
    )

    trainer.trav_head.eval()
    trainer.semantic_module.eval()

    # LoftUp is used only for feature extraction
    trainer.loftup.eval()

    print("Checkpoint loaded:")
    print(CHECKPOINT)

    return trainer, device


# ============================================================
# VGN SINGLE-IMAGE TRAVERSABILITY
# ============================================================

@torch.no_grad()
def predict_traversability(
    trainer,
    device,
    image_path
):

    img_bgr = cv2.imread(
        image_path,
        cv2.IMREAD_COLOR
    )

    if img_bgr is None:
        raise RuntimeError(
            f"Could not read image: {image_path}"
        )

    original_h, original_w = img_bgr.shape[:2]

    img_rgb = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2RGB
    )

    img_tensor = fast_preprocess(
        img_rgb
    ).float().to(device)

    # --------------------------------------------
    # SAME VGN TRAVERSABILITY PIPELINE
    # --------------------------------------------

    _, _, hr_feats = trainer.loftup(
        img_tensor
    )

    F_proj, _ = trainer.semantic_module(
        hr_feats
    )

    trav = torch.sigmoid(
        trainer.trav_head(
            F_proj,
            out_size=(224, 224)
        )
    )

    # [1,1,224,224] -> [224,224]

    trav_np = (
        trav[0, 0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    trav_np = np.nan_to_num(
        trav_np,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    trav_np = np.clip(
        trav_np,
        0.0,
        1.0
    )

    # ------------------------------------------------
    # CHUNGUS annotations use ORIGINAL image pixels.
    # Therefore resize prediction back to original H,W.
    # ------------------------------------------------

    trav_original = cv2.resize(
        trav_np,
        (original_w, original_h),
        interpolation=cv2.INTER_LINEAR
    )

    trav_original = np.clip(
        trav_original,
        0.0,
        1.0
    ).astype(np.float32)

    return trav_original


# ============================================================
# SAVE PREDICTION
# ============================================================

def save_prediction(
    image_name,
    trav_map
):

    base_name = os.path.splitext(
        image_name
    )[0]

    # ------------------------------------------------
    # RAW FLOAT MAP
    # ------------------------------------------------

    npy_path = os.path.join(
        NPY_DIR,
        base_name + ".npy"
    )

    np.save(
        npy_path,
        trav_map.astype(np.float32)
    )

    # ------------------------------------------------
    # VISUALIZATION
    #
    # low traversability  -> BLUE
    # high traversability -> RED
    # ------------------------------------------------

    vis = (
        np.clip(trav_map, 0.0, 1.0)
        * 255.0
    ).astype(np.uint8)

    vis = cv2.applyColorMap(
        vis,
        cv2.COLORMAP_JET
    )

    vis_path = os.path.join(
        VIS_DIR,
        base_name + ".png"
    )

    cv2.imwrite(
        vis_path,
        vis
    )


# ============================================================
# GET IMAGES REQUIRED BY CHUNGUS VALIDATION CSV
# ============================================================

def get_unique_validation_images(csv_path):

    csv = pd.read_csv(
        csv_path
    )

    image_names = set()

    for _, entry in csv.iterrows():

        image_names.add(
            entry["imageA_name"]
        )

        image_names.add(
            entry["imageB_name"]
        )

    return sorted(
        image_names
    )


# ============================================================
# PHASE 1
# VGN INFERENCE
# ============================================================

def generate_predictions(
    trainer,
    device
):

    print("\n========================================")
    print("PHASE 1: VGN PREDICTIONS")
    print("========================================")

    image_names = get_unique_validation_images(
        CSV_PATH
    )

    print(
        f"Unique validation images: "
        f"{len(image_names)}"
    )

    processed = 0
    skipped = 0

    for image_name in tqdm(
        image_names,
        desc="VGN inference"
    ):

        image_path = os.path.join(
            IMAGE_FOLDER,
            image_name
        )

        base_name = os.path.splitext(
            image_name
        )[0]

        npy_path = os.path.join(
            NPY_DIR,
            base_name + ".npy"
        )

        vis_path = os.path.join(
            VIS_DIR,
            base_name + ".png"
        )

        # ------------------------------------------------
        # Resume support
        # ------------------------------------------------

        if (
            os.path.exists(npy_path)
            and os.path.exists(vis_path)
        ):
            skipped += 1
            continue

        if not os.path.exists(image_path):

            print(
                f"\nWARNING: Missing image: "
                f"{image_path}"
            )

            continue

        trav_map = predict_traversability(
            trainer,
            device,
            image_path
        )

        save_prediction(
            image_name,
            trav_map
        )

        processed += 1

    print("\nPrediction generation complete.")

    print(
        "Processed:",
        processed
    )

    print(
        "Already existed / skipped:",
        skipped
    )


# ============================================================
# LOAD SAVED VGN PREDICTION
# ============================================================

def load_prediction(
    image_name
):

    base_name = os.path.splitext(
        image_name
    )[0]

    npy_path = os.path.join(
        NPY_DIR,
        base_name + ".npy"
    )

    if not os.path.exists(
        npy_path
    ):
        raise FileNotFoundError(
            f"Missing prediction: {npy_path}"
        )

    prediction = np.load(
        npy_path
    ).astype(np.float32)

    return prediction


# ============================================================
# PHASE 2
# EXACT CHUNGUS HDR EVALUATION LOGIC
# ============================================================

def evaluate_hdr(
    csv_path,
    thresholds
):

    print("\n========================================")
    print("PHASE 2: CHUNGUS HDR EVALUATION")
    print("========================================")

    # ------------------------------------------------
    # EXACTLY LIKE CHUNGUS:
    # Read CSV
    # ------------------------------------------------

    csv = pd.read_csv(
        csv_path
    )

    # ------------------------------------------------
    # EXACTLY LIKE CHUNGUS:
    # Store disagreement flags per threshold
    # ------------------------------------------------

    results = {
        t: []
        for t in thresholds
    }

    total_annotations = 0

    for entry_index in tqdm(
        range(len(csv)),
        desc="HDR evaluation"
    ):

        entry = csv.iloc[
            entry_index
        ]

        # ------------------------------------------------
        # EXACT CHUNGUS FORMAT:
        #
        # [i1, x1, y1, i2, x2, y2, label]
        # ------------------------------------------------

        annotations = [
            [
                int(l)
                for l
                in s[1:-1].split(",")
            ]
            for s
            in entry["labels"].split(";")
        ]

        total_annotations += len(
            annotations
        )

        # ------------------------------------------------
        # CHANGED ONLY HERE:
        # instead of CHUNGUS network inference,
        # load VGN predictions
        # ------------------------------------------------

        predictionA = load_prediction(
            entry["imageA_name"]
        )

        predictionB = load_prediction(
            entry["imageB_name"]
        )

        # ------------------------------------------------
        # Ensure prediction resolution matches
        # CHUNGUS annotation coordinates
        # ------------------------------------------------

        expected_w = int(
            entry["width"]
        )

        expected_h = int(
            entry["height"]
        )

        assert predictionA.shape[1] == expected_w
        assert predictionA.shape[0] == expected_h

        assert predictionB.shape[1] == expected_w
        assert predictionB.shape[0] == expected_h

        # ------------------------------------------------
        # EXACTLY equivalent to:
        #
        # predictions = torch.stack(
        #     [predictionA, predictionB],
        #     dim=0
        # )
        #
        # shape = [2,H,W]
        # ------------------------------------------------

        predictions = np.stack(
            [
                predictionA,
                predictionB
            ],
            axis=0
        )

        # ====================================================
        # EXACT CHUNGUS DISAGREEMENT CODE
        # ====================================================

        for threshold in thresholds:

            for a in annotations:

                # first is image index,
                # then y,
                # then x

                p_A = float(
                    predictions[
                        a[0],
                        a[2],
                        a[1]
                    ]
                )

                p_B = float(
                    predictions[
                        a[3],
                        a[5],
                        a[4]
                    ]
                )

                # human label

                l = a[6]

                # EXACT CHUNGUS

                diff = p_B - p_A

                # Decision

                if diff > threshold:

                    p = 1

                elif diff < -threshold:

                    p = -1

                else:

                    p = 0

                # EXACT CHUNGUS HDR:
                # True = disagreement/error

                results[
                    threshold
                ].append(
                    l != p
                )

    # ------------------------------------------------
    # EXACT CHUNGUS:
    # Mean disagreement rate
    # ------------------------------------------------

    results = {
        k: np.array(
            v,
            dtype=np.float32
        ).mean()
        for k, v
        in results.items()
    }

    return (
        results,
        total_annotations,
        len(csv)
    )


# ============================================================
# SAVE METRICS
# ============================================================

def save_metrics(
    results,
    total_annotations,
    num_pairs
):

    txt_path = os.path.join(
        OUTPUT_ROOT,
        "metrics.txt"
    )

    json_path = os.path.join(
        OUTPUT_ROOT,
        "metrics.json"
    )

    # ------------------------------------------------
    # TXT
    # ------------------------------------------------

    with open(
        txt_path,
        "w"
    ) as f:

        f.write(
            f"Experiment: "
            f"{EXPERIMENT_NAME}\n"
        )

        f.write(
            f"CSV image-pair entries: "
            f"{num_pairs}\n"
        )

        f.write(
            f"Human annotations: "
            f"{total_annotations}\n\n"
        )

        for threshold in THRESHOLDS:

            f.write(
                f"HDR @ "
                f"{threshold:.2f} = "
                f"{results[threshold]:.6f}\n"
            )

    # ------------------------------------------------
    # JSON
    # ------------------------------------------------

    json_data = {
        "experiment":
            EXPERIMENT_NAME,

        "csv_image_pair_entries":
            int(num_pairs),

        "human_annotations":
            int(total_annotations),

        "hdr": {
            str(threshold):
                float(
                    results[
                        threshold
                    ]
                )
            for threshold
            in THRESHOLDS
        }
    }

    with open(
        json_path,
        "w"
    ) as f:

        json.dump(
            json_data,
            f,
            indent=4
        )

    print("\nSaved:")
    print(txt_path)
    print(json_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========================================")
    print("VGN -> CHUNGUS REAL")
    print("Independent Traversability Evaluation")
    print("========================================")

    print("\nImage folder:")
    print(IMAGE_FOLDER)

    print("\nAnnotation CSV:")
    print(CSV_PATH)

    print("\nOutput:")
    print(OUTPUT_ROOT)

    # ------------------------------------------------
    # Load VGN
    # ------------------------------------------------

    trainer, device = load_vgn()

    # ------------------------------------------------
    # Phase 1
    # ------------------------------------------------

    generate_predictions(
        trainer,
        device
    )

    # ------------------------------------------------
    # Free some GPU memory before evaluation
    # ------------------------------------------------

    del trainer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------
    # Phase 2
    # ------------------------------------------------

    results, total_annotations, num_pairs = evaluate_hdr(
        CSV_PATH,
        THRESHOLDS
    )

    # ------------------------------------------------
    # Print results
    # ------------------------------------------------

    print("\n========================================")
    print("FINAL RESULTS")
    print("========================================")

    print(
        "Experiment:",
        EXPERIMENT_NAME
    )

    print(
        "Human annotations:",
        total_annotations
    )

    print()

    for threshold in THRESHOLDS:

        print(
            "HDR @ {:.2f} = {:.6f}".format(
                threshold,
                results[threshold]
            )
        )

    print(
        "\nLower HDR = better "
        "agreement with human annotations."
    )

    # ------------------------------------------------
    # Save
    # ------------------------------------------------

    save_metrics(
        results,
        total_annotations,
        num_pairs
    )

    print("\nDONE")


# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":

    main()