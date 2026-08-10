#!/usr/bin/env python3

import os
import sys
import json
import cv2
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

from segment_anything import sam_model_registry, SamPredictor

import groundingdino.datasets.transforms as T
from groundingdino.models import build_model
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap


# ============================================================
# PATHS
# ============================================================

VGN_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(VGN_DIR)
)

EXPERIMENT_NAME = "teacher_to_chungus_real"


# ============================================================
# CHUNGUS REAL DATA
# ============================================================

CHUNGUS_ROOT = "/home/soicroot/Downloads/test/CHUNGUS"

IMAGE_FOLDER = os.path.join(
    CHUNGUS_ROOT,
    "offline/data/sim/images"
)

CSV_PATH = os.path.join(
    CHUNGUS_ROOT,
    "offline/data/sim/val_sim_combined.csv"
)


# ============================================================
# TEACHER MODEL PATHS
# CHANGE THESE IF NEEDED
# ============================================================

# ============================================================
# TEACHER MODEL PATHS
# ============================================================

PROJECT_ROOT = "/home/soicroot/Downloads/test/VGN"

DINO_CONFIG = os.path.join(
    PROJECT_ROOT,
    "third_party",
    "Grounded-Segment-Anything",
    "GroundingDINO",
    "groundingdino",
    "config",
    "GroundingDINO_SwinT_OGC.py"
)

DINO_CKPT = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "groundingdino_swint_ogc.pth"
)

SAM_CKPT = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "sam_vit_h_4b8939.pth"
)

# ============================================================
# OUTPUT
# ============================================================

OUTPUT_ROOT = os.path.join(
    PROJECT_ROOT,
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


# ============================================================
# HDR THRESHOLDS
# ============================================================

THRESHOLDS = [
    0.1,
    0.25,
    0.5
]


# ============================================================
# TEACHER
# ============================================================

class GroundedSAMTeacher:

    def __init__(
        self,
        dino_config,
        dino_ckpt,
        sam_ckpt,
        device="cuda"
    ):

        self.device = device

        # ----------------------------------------------------
        # GroundingDINO
        # ----------------------------------------------------

        args = SLConfig.fromfile(
            dino_config
        )

        args.device = device

        self.model = build_model(
            args
        )

        checkpoint = torch.load(
            dino_ckpt,
            map_location="cpu"
        )

        self.model.load_state_dict(
            clean_state_dict(
                checkpoint["model"]
            ),
            strict=False
        )

        self.model.eval().to(
            device
        )

        # ----------------------------------------------------
        # Feature hook
        # ----------------------------------------------------

        self._feat_cache = {}

        def save_feat(name):

            def hook(
                module,
                input,
                output
            ):

                self._feat_cache[
                    name
                ] = output

            return hook

        self.model.transformer.register_forward_hook(
            save_feat(
                "transformer_out"
            )
        )

        # ----------------------------------------------------
        # SAM
        # ----------------------------------------------------

        sam = sam_model_registry[
            "vit_h"
        ](
            checkpoint=sam_ckpt
        )

        sam.to(
            device
        )

        self.predictor = SamPredictor(
            sam
        )

        # ----------------------------------------------------
        # GroundingDINO transform
        # ----------------------------------------------------

        self.transform = T.Compose([
            T.RandomResize(
                [800],
                max_size=1333
            ),

            T.ToTensor(),

            T.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            ),
        ])

        # ----------------------------------------------------
        # SAME ORIGINAL TEACHER PROMPT
        # ----------------------------------------------------

        self.prompt = (
            "road. pavement. sidewalk. concrete. "
            "grass. lawn. soil. dirt. gravel. "
            "mulch. sand. snow. mud. shrub. "
            "tree. root. stone. rock. boulder. leaves. "
            "building. fence. pole. car. person. water. "
            "sky. bush. bushes. cloud."
        )


    # ========================================================
    # TRAVERSABILITY RANGE MAP
    # ========================================================

    def _range_map(
        self,
        phrase,
        prob
    ):

        if phrase in [
            "road",
            "pavement",
            "sidewalk",
            "concrete"
        ]:

            a, b = 0.75, 1.0

        elif phrase in [
            "grass",
            "lawn",
            "soil",
            "gravel"
        ]:

            a, b = 0.5, 0.75

        elif phrase in [
            "mulch",
            "sand",
            "dirt",
            "snow",
            "mud"
        ]:

            a, b = 0.3, 0.5

        else:

            return 0.0

        return (
            a
            + prob * (b - a)
        )


    # ========================================================
    # GET DINO BOXES + TRAV VALUES
    # ========================================================

    def _get_boxes_trav(
        self,
        image_tensor,
        caption,
        box_thresh=0.15,
        text_thresh=0.15
    ):

        if not caption.endswith(
            "."
        ):

            caption += "."

        with torch.no_grad():

            outputs = self.model(
                image_tensor[
                    None
                ].to(
                    self.device
                ),
                captions=[
                    caption
                ]
            )

        feat = self._feat_cache[
            "transformer_out"
        ]

        query_feat = feat[
            0
        ][
            -1
        ][
            0
        ]

        logits = outputs[
            "pred_logits"
        ].cpu().sigmoid()[
            0
        ]

        boxes = outputs[
            "pred_boxes"
        ].cpu()[
            0
        ]

        filt = (
            logits.max(
                dim=1
            )[0]
            > box_thresh
        )

        logits_f = logits[
            filt
        ]

        boxes_f = boxes[
            filt
        ]

        decoder_feat_f = query_feat[
            filt
        ]

        tokenizer = self.model.tokenizer

        tokenized = tokenizer(
            caption
        )

        trav_values = []
        phrases_out = []

        for logit in logits_f:

            posmap = (
                logit
                > text_thresh
            )

            phrase = get_phrases_from_posmap(
                posmap,
                tokenized,
                tokenizer
            ).strip()

            if phrase == "":

                phrase = "unknown"

            else:

                phrase = phrase.split()[
                    0
                ]

            score = float(
                logit.max().item()
            )

            T_box = self._range_map(
                phrase,
                score
            )

            trav_values.append(
                T_box
            )

            phrases_out.append(
                phrase
            )

        return (
            boxes_f,
            trav_values,
            decoder_feat_f,
            phrases_out
        )


    # ========================================================
    # GET SAM MASKS
    # ========================================================

    def _get_masks_with_trav(
        self,
        image_np,
        image_tensor,
        image_pil
    ):

        (
            boxes,
            trav_values,
            dec_feats,
            phrases
        ) = self._get_boxes_trav(
            image_tensor,
            self.prompt
        )

        if boxes.numel() == 0:

            return []

        W, H = image_pil.size

        for i in range(
            boxes.size(0)
        ):

            boxes[i] = boxes[i] * torch.tensor(
                [
                    W,
                    H,
                    W,
                    H
                ]
            )

            boxes[i][
                :2
            ] -= (
                boxes[i][2:]
                / 2
            )

            boxes[i][
                2:
            ] += boxes[i][
                :2
            ]

        boxes_cpu = boxes.cpu()

        t_boxes = (
            self.predictor
            .transform
            .apply_boxes_torch(
                boxes_cpu,
                image_np.shape[
                    :2
                ]
            )
            .to(
                self.device
            )
        )

        masks, _, _ = (
            self.predictor
            .predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=t_boxes,
                multimask_output=False
            )
        )

        region_info = []

        for (
            m,
            T_box,
            f,
            phrase
        ) in zip(
            masks,
            trav_values,
            dec_feats,
            phrases
        ):

            m_np = (
                m[
                    0
                ]
                .cpu()
                .numpy()
                .astype(
                    bool
                )
            )

            region_info.append({
                "mask":
                    m_np,

                "trav":
                    T_box,

                "feat":
                    f.detach().cpu(),

                "phrase":
                    phrase
            })

        return region_info


    # ========================================================
    # SINGLE IMAGE PREDICTION
    # ========================================================

    @torch.no_grad()
    def predict_single(
        self,
        image_rgb
    ):

        H, W = image_rgb.shape[
            :2
        ]

        sum_map = np.zeros(
            (
                H,
                W
            ),
            dtype=np.float32
        )

        count_map = np.zeros(
            (
                H,
                W
            ),
            dtype=np.float32
        )

        image_pil = Image.fromarray(
            image_rgb
        )

        image_tensor, _ = self.transform(
            image_pil,
            None
        )

        self.predictor.set_image(
            image_rgb
        )

        regions = self._get_masks_with_trav(
            image_rgb,
            image_tensor,
            image_pil
        )

        for region in regions:

            mask = region[
                "mask"
            ]

            T_box = region[
                "trav"
            ]

            if T_box <= 0:

                continue

            sum_map[
                mask
            ] += T_box

            count_map[
                mask
            ] += 1

        # ----------------------------------------------------
        # SAME ORIGINAL TEACHER MAP CONSTRUCTION
        # ----------------------------------------------------

        trav_map = (
            sum_map
            / (
                count_map
                + 1e-6
            )
        )

        hole_mask = (
            count_map
            == 0
        )

        filled = cv2.blur(
            trav_map,
            (
                7,
                7
            )
        )

        trav_map[
            hole_mask
        ] = filled[
            hole_mask
        ]

        trav_map = np.nan_to_num(
            trav_map,
            nan=0.0,
            posinf=1.0,
            neginf=0.0
        )

        trav_map = np.clip(
            trav_map,
            0.0,
            1.0
        ).astype(
            np.float32
        )

        return (
            trav_map,
            regions
        )


# ============================================================
# LOAD TEACHER
# ============================================================

def load_teacher():

    print(
        "\n========================================"
    )

    print(
        "Loading GroundedSAM Teacher"
    )

    print(
        "========================================"
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device
    )

    teacher = GroundedSAMTeacher(
        dino_config=DINO_CONFIG,
        dino_ckpt=DINO_CKPT,
        sam_ckpt=SAM_CKPT,
        device=device
    )

    print(
        "Teacher loaded."
    )

    return teacher


# ============================================================
# GET UNIQUE CHUNGUS VALIDATION IMAGES
# ============================================================

def get_unique_validation_images(
    csv_path
):

    csv = pd.read_csv(
        csv_path
    )

    image_names = set()

    for _, entry in csv.iterrows():

        image_names.add(
            entry[
                "imageA_name"
            ]
        )

        image_names.add(
            entry[
                "imageB_name"
            ]
        )

    return sorted(
        image_names
    )


# ============================================================
# SAVE TEACHER PREDICTION
# ============================================================

def save_prediction(
    image_name,
    trav_map
):

    base_name = os.path.splitext(
        image_name
    )[0]

    # --------------------------------------------------------
    # RAW NPY
    # --------------------------------------------------------

    npy_path = os.path.join(
        NPY_DIR,
        base_name
        + ".npy"
    )

    np.save(
        npy_path,
        trav_map.astype(
            np.float32
        )
    )

    # --------------------------------------------------------
    # VISUALIZATION
    # BLUE = low
    # RED = high
    # --------------------------------------------------------

    vis = (
        np.clip(
            trav_map,
            0.0,
            1.0
        )
        * 255.0
    ).astype(
        np.uint8
    )

    vis = cv2.applyColorMap(
        vis,
        cv2.COLORMAP_JET
    )

    vis_path = os.path.join(
        VIS_DIR,
        base_name
        + ".png"
    )

    cv2.imwrite(
        vis_path,
        vis
    )


# ============================================================
# PHASE 1
# TEACHER PREDICTIONS
# ============================================================

def generate_predictions(
    teacher
):

    print(
        "\n========================================"
    )

    print(
        "PHASE 1: TEACHER PREDICTIONS"
    )

    print(
        "========================================"
    )

    image_names = (
        get_unique_validation_images(
            CSV_PATH
        )
    )

    print(
        "Unique validation images:",
        len(
            image_names
        )
    )

    processed = 0
    skipped = 0

    for image_name in tqdm(
        image_names,
        desc="Teacher inference"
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
            base_name
            + ".npy"
        )

        vis_path = os.path.join(
            VIS_DIR,
            base_name
            + ".png"
        )

        # ----------------------------------------------------
        # Resume support
        # ----------------------------------------------------

        if (
            os.path.exists(
                npy_path
            )
            and os.path.exists(
                vis_path
            )
        ):

            skipped += 1

            continue

        if not os.path.exists(
            image_path
        ):

            print(
                "\nWARNING: Missing image:",
                image_path
            )

            continue

        image_bgr = cv2.imread(
            image_path,
            cv2.IMREAD_COLOR
        )

        if image_bgr is None:

            print(
                "\nWARNING: Could not read:",
                image_path
            )

            continue

        image_rgb = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2RGB
        )

        trav_map, _ = (
            teacher.predict_single(
                image_rgb
            )
        )

        save_prediction(
            image_name,
            trav_map
        )

        processed += 1

    print(
        "\nPrediction generation complete."
    )

    print(
        "Processed:",
        processed
    )

    print(
        "Already existed / skipped:",
        skipped
    )


# ============================================================
# LOAD SAVED PREDICTION
# ============================================================

def load_prediction(
    image_name
):

    base_name = os.path.splitext(
        image_name
    )[0]

    npy_path = os.path.join(
        NPY_DIR,
        base_name
        + ".npy"
    )

    if not os.path.exists(
        npy_path
    ):

        raise FileNotFoundError(
            f"Missing prediction: {npy_path}"
        )

    return np.load(
        npy_path
    ).astype(
        np.float32
    )


# ============================================================
# PHASE 2
# EXACT CHUNGUS HDR LOGIC
# ============================================================

def evaluate_hdr(
    csv_path,
    thresholds
):

    print(
        "\n========================================"
    )

    print(
        "PHASE 2: CHUNGUS HDR EVALUATION"
    )

    print(
        "========================================"
    )

    csv = pd.read_csv(
        csv_path
    )

    results = {
        t: []
        for t
        in thresholds
    }

    total_annotations = 0

    for entry_index in tqdm(
        range(
            len(
                csv
            )
        ),
        desc="HDR evaluation"
    ):

        entry = csv.iloc[
            entry_index
        ]

        # ----------------------------------------------------
        # EXACT CHUNGUS ANNOTATION PARSING
        # [i1,x1,y1,i2,x2,y2,label]
        # ----------------------------------------------------

        annotations = [
            [
                int(
                    l
                )
                for l
                in s[
                    1:-1
                ].split(
                    ","
                )
            ]
            for s
            in entry[
                "labels"
            ].split(
                ";"
            )
        ]

        total_annotations += len(
            annotations
        )

        predictionA = load_prediction(
            entry[
                "imageA_name"
            ]
        )

        predictionB = load_prediction(
            entry[
                "imageB_name"
            ]
        )

        expected_w = int(
            entry[
                "width"
            ]
        )

        expected_h = int(
            entry[
                "height"
            ]
        )

        # ----------------------------------------------------
        # Teacher output should already equal original image size
        # ----------------------------------------------------

        assert (
            predictionA.shape[
                1
            ]
            == expected_w
        )

        assert (
            predictionA.shape[
                0
            ]
            == expected_h
        )

        assert (
            predictionB.shape[
                1
            ]
            == expected_w
        )

        assert (
            predictionB.shape[
                0
            ]
            == expected_h
        )

        predictions = np.stack(
            [
                predictionA,
                predictionB
            ],
            axis=0
        )

        # ====================================================
        # EXACT CHUNGUS HDR CODE
        # ====================================================

        for threshold in thresholds:

            for a in annotations:

                p_A = float(
                    predictions[
                        a[
                            0
                        ],
                        a[
                            2
                        ],
                        a[
                            1
                        ]
                    ]
                )

                p_B = float(
                    predictions[
                        a[
                            3
                        ],
                        a[
                            5
                        ],
                        a[
                            4
                        ]
                    ]
                )

                l = a[
                    6
                ]

                diff = (
                    p_B
                    - p_A
                )

                if (
                    diff
                    > threshold
                ):

                    p = 1

                elif (
                    diff
                    < -threshold
                ):

                    p = -1

                else:

                    p = 0

                results[
                    threshold
                ].append(
                    l != p
                )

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
        len(
            csv
        )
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
                "HDR @ {:.2f} = {:.6f}\n".format(
                    threshold,
                    results[
                        threshold
                    ]
                )
            )

    json_data = {
        "experiment":
            EXPERIMENT_NAME,

        "csv_image_pair_entries":
            int(
                num_pairs
            ),

        "human_annotations":
            int(
                total_annotations
            ),

        "hdr": {
            str(
                threshold
            ):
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

    print(
        "\nSaved:"
    )

    print(
        txt_path
    )

    print(
        json_path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n========================================"
    )

    print(
        "GROUNDedSAM TEACHER -> CHUNGUS REAL"
    )

    print(
        "Independent Traversability Evaluation"
    )

    print(
        "========================================"
    )

    print(
        "\nImage folder:"
    )

    print(
        IMAGE_FOLDER
    )

    print(
        "\nAnnotation CSV:"
    )

    print(
        CSV_PATH
    )

    print(
        "\nOutput:"
    )

    print(
        OUTPUT_ROOT
    )

    # --------------------------------------------------------
    # Load teacher
    # --------------------------------------------------------

    teacher = load_teacher()

    # --------------------------------------------------------
    # Phase 1
    # --------------------------------------------------------

    generate_predictions(
        teacher
    )

    # --------------------------------------------------------
    # Free GPU memory
    # --------------------------------------------------------

    del teacher

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Phase 2
    # --------------------------------------------------------

    (
        results,
        total_annotations,
        num_pairs
    ) = evaluate_hdr(
        CSV_PATH,
        THRESHOLDS
    )

    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    print(
        "\n========================================"
    )

    print(
        "FINAL RESULTS"
    )

    print(
        "========================================"
    )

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
                results[
                    threshold
                ]
            )
        )

    print(
        "\nLower HDR = better agreement "
        "with human annotations."
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    save_metrics(
        results,
        total_annotations,
        num_pairs
    )

    print(
        "\nDONE"
    )


# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":

    main()