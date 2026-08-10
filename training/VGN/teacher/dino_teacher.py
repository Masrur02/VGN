import torch
import numpy as np
import cv2
from PIL import Image

from segment_anything import sam_model_registry, SamPredictor
import groundingdino.datasets.transforms as T
from groundingdino.models import build_model
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap

class GroundedSAMTeacher:
    def __init__(self, dino_config, dino_ckpt, sam_ckpt, device="cuda"):

        self.device = device

        args = SLConfig.fromfile(dino_config)
        args.device = device

        self.model = build_model(args)
        checkpoint = torch.load(dino_ckpt, map_location="cpu")
        self.model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
        self.model.eval().to(device)

        # ---------------- Feature hook ----------------
        self._feat_cache = {}

        def save_feat(name):
            def hook(module, input, output):
                self._feat_cache[name] = output
            return hook

        self.model.transformer.register_forward_hook(
            save_feat("transformer_out")
        )

        self.predictor = SamPredictor(
            sam_model_registry["vit_h"](checkpoint=sam_ckpt).to(device)
        )

        self.transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225]),
        ])

        self.prompt = (
            "road. pavement. sidewalk. concrete. "
            "grass. lawn. soil. dirt. gravel. "
            "mulch. sand. snow. mud. shrub. . "
            "tree. root. stone. rock. boulder. leaves. building. fence. pole. car. person. water. sky. bush. bushes. cloud.  "
        )
        

    # ------------------------------------------------
    def _range_map(self, phrase, prob):

        if phrase in ["road", "pavement", "sidewalk", "concrete"]:
            a, b = 0.75, 1.0
        elif phrase in ["grass", "lawn", "soil", "gravel"]:
            a, b = 0.5, 0.75
        elif phrase in ["mulch", "sand", "dirt", "snow", "mud"]:
            a, b = 0.3, 0.5
        else:
            return 0
        return a + prob * (b - a)
    

    # ------------------------------------------------
    def _get_boxes_trav(self, image_tensor, caption,
                        box_thresh=0.15, text_thresh=0.15):

        if not caption.endswith("."):
            caption += "."

        with torch.no_grad():
            outputs = self.model(image_tensor[None].to(self.device),
                                 captions=[caption])

        feat = self._feat_cache["transformer_out"]
        query_feat = feat[0][-1][0]   # [num_queries, 256]

        logits = outputs["pred_logits"].cpu().sigmoid()[0]
        boxes = outputs["pred_boxes"].cpu()[0]

        filt = logits.max(dim=1)[0] > box_thresh

        logits_f = logits[filt]
        boxes_f = boxes[filt]
        decoder_feat_f = query_feat[filt]   # teacher semantic tokens

        tokenizer = self.model.tokenizer
        tokenized = tokenizer(caption)

        trav_values = []
        phrases_out = []

        # -------- FIXED phrase extraction --------
        for logit in logits_f:

            posmap = logit > text_thresh
            phrase = get_phrases_from_posmap(
                posmap, tokenized, tokenizer
            ).strip()

            if phrase == "":
                phrase = "unknown"
            else:
                phrase = phrase.split()[0]

            score = float(logit.max().item())

            T_box = self._range_map(phrase, score)

            trav_values.append(T_box)
            phrases_out.append(phrase)

        return boxes_f, trav_values, decoder_feat_f, phrases_out

    # ------------------------------------------------
    def _get_masks_with_trav(self, image_np, image_tensor, image_pil):

        boxes, trav_values, dec_feats, phrases = \
            self._get_boxes_trav(image_tensor, self.prompt)

        if boxes.numel() == 0:
            return []

        W, H = image_pil.size

        for i in range(boxes.size(0)):
            boxes[i] = boxes[i] * torch.tensor([W, H, W, H])
            boxes[i][:2] -= boxes[i][2:] / 2
            boxes[i][2:] += boxes[i][:2]

        boxes_cpu = boxes.cpu()

        t_boxes = self.predictor.transform.apply_boxes_torch(
            boxes_cpu, image_np.shape[:2]
        ).to(self.device)

        masks, _, _ = self.predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=t_boxes,
            multimask_output=False,
        )

        region_info = []

        for m, T, f, phrase in zip(masks, trav_values, dec_feats, phrases):

            m_np = m[0].cpu().numpy().astype(bool)

            region_info.append({
                "mask": m_np,
                "trav": T,
                "feat": f.detach().cpu(),   # 256-d teacher token
                "phrase": phrase
            })

        return region_info

    # ------------------------------------------------
    def predict(self, images_np):

        overlays = []
        trav_maps = []
        teacher_regions_all = []

        for image_np in images_np:

            H, W = image_np.shape[:2]

            sum_map   = np.zeros((H, W), dtype=np.float32)
            count_map = np.zeros((H, W), dtype=np.float32)

            image_pil = Image.fromarray(image_np)
            image_tensor, _ = self.transform(image_pil, None)
            self.predictor.set_image(image_np)

            regions = self._get_masks_with_trav(
                image_np, image_tensor, image_pil
            )
           

            for region in regions:

                mask = region["mask"]
                T_box = region["trav"]

                if T_box <= 0:
                    continue

                sum_map[mask]   += T_box
                count_map[mask] += 1

        
                

            

            trav_map = sum_map / (count_map + 1e-6)
            hole_mask = (count_map == 0)
            #trav_map[hole_mask] = 0.20
            filled = cv2.blur(trav_map, (7,7))
            trav_map[hole_mask] = filled[hole_mask]
    
         
# 🔍 DEBUG END
            # ------------------- নতুন অংশ শেষ -------------------

            
            #--------------- try ----------------------------
           
            jet = cv2.applyColorMap(
                (trav_map * 255).astype(np.uint8),
                cv2.COLORMAP_JET
            )

            overlay = cv2.addWeighted(image_np, 0.5, jet, 0.5, 0)

            overlays.append(overlay)
            trav_maps.append(trav_map)
            teacher_regions_all.append(regions)

        return np.stack(overlays), np.stack(trav_maps), teacher_regions_all



