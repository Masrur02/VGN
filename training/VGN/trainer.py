import os
import cv2
import yaml
import torch
import itertools
import numpy as np
import torch.nn.functional as F
from pathlib import Path
from .datasets import build_loader
from .student.loftup_wrapper import LoftUpWrapper

try:
    from .teacher.dino_teacher import GroundedSAMTeacher
except ImportError:
    GroundedSAMTeacher = None

from .student.adapter import TravAdapter
from .losses.huber import HuberLoss
from .utils.exp import setup_workdir
from .utils.logger import Logger
from .utils.time_utils import TimeTracker
from .utils.metrics import compute_metrics, build_val_msg
from .utils.evaluator import evaluate_with_cache
from .student.condensation import SemanticModule
from .losses.distill import semantic_alignment_loss
from .teacher.planner import ValueFunction
from .student.PC import StudentPlanner
from .utils.metrics import compute_value_train_metrics
from .utils.metrics import compute_value_metrics

THIS_DIR = Path(__file__).resolve().parent
if "VGN_ROOT" not in os.environ:
    raise RuntimeError(
        "Please source setup_vgn.sh first"
    )

VGN_ROOT = Path(os.environ["VGN_ROOT"])
DEFAULT_CFG = THIS_DIR / "config" / "base.yaml"


def load_paths_cfg():
    cfg_path = THIS_DIR / "config" / "paths.yaml"

    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    return cfg

def get_dataset_cfg(name):
    return str(
        THIS_DIR / "config" / "datasets" / f"{name}.yaml"
    )


def resolve_vgn_path(path):
    path = Path(path)

    if path.is_absolute():
        return str(path)

    return str(VGN_ROOT / path)


class TravLiteTrainer:
    def __init__(self, cfg_path=str(DEFAULT_CFG), exp_cfg_path=None, mode="train"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with open(cfg_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        if exp_cfg_path is None:
            raise ValueError("exp_cfg_path must be provided")

        with open(exp_cfg_path, "r") as f:
            self.exp_cfg = yaml.safe_load(f)

        self.task_name = self.exp_cfg["task_name"]

        train_name = self.exp_cfg["train_dataset"]
        val_name   = self.exp_cfg["val_dataset"]
        test_name  = self.exp_cfg["test_dataset"]

        self.max_iters = self.cfg["train"]["max_iters"]
        self.iter = 0
        if mode == "train":
            self.work_dir, self.ckpt_dir, self.log_dir, self.vis_dir = \
                setup_workdir(
                    self.cfg,
                    cfg_path=cfg_path,
                    task_name=self.exp_cfg["task_name"]
                )

        self.time_tracker = TimeTracker(self.max_iters)

       

       
        if mode == "train":
            self.loader = build_loader(get_dataset_cfg(train_name), split="train")
            self.data_iter = itertools.cycle(self.loader)

            self.val_loader = build_loader(get_dataset_cfg(val_name), split="val")
            self.test_loader = build_loader(get_dataset_cfg(test_name), split="test")
        else:
            self.loader = None
            self.val_loader = None
            self.test_loader = None



        self.loftup = LoftUpWrapper().to(self.device)
        self.loftup.eval()
        for p in self.loftup.parameters():
            p.requires_grad = False


        
        

        self.vis_interval =1000
        self.num_goals =1

        

        #----------- Use this only when you need to save the cache ------------------
        if mode == "train":
            self.val_cache_dir = os.path.join(
                self.work_dir,
                "cache",
                val_name.lower()
            )

            os.makedirs(self.val_cache_dir, exist_ok=True)


        #---------------------------------------------



        


        if mode == "train":

            self.train_teacher_dir = os.path.join(
                self.vis_dir,
                "teacher"
            )

            self.train_student_dir = os.path.join(
                self.vis_dir,
                "student"
            )

            self.rgb_dir = os.path.join(
                self.vis_dir,
                "rgb"
            )

            for base_dir in [
                self.train_teacher_dir,
                self.train_student_dir
            ]:
                os.makedirs(base_dir, exist_ok=True)
                os.makedirs(os.path.join(base_dir, "cost"), exist_ok=True)
                os.makedirs(os.path.join(base_dir, "trav_gt"), exist_ok=True)
                os.makedirs(os.path.join(base_dir, "trav_pred"), exist_ok=True)

            os.makedirs(
                self.rgb_dir,
                exist_ok=True
            )

        # ---------------- planner ----------------
        if mode == "train":
            self.planner = ValueFunction()
        else:
            self.planner = None

        # ---------------- teacher ----------------
        
        if mode == "train" and GroundedSAMTeacher is not None:

            paths_cfg = load_paths_cfg()

            dino_config = resolve_vgn_path(
                paths_cfg["grounding_dino"]["config"]
            )

            dino_ckpt = resolve_vgn_path(
                paths_cfg["grounding_dino"]["checkpoint"]
            )

            sam_ckpt = resolve_vgn_path(
                paths_cfg["sam"]["checkpoint"]
            )

            self.GroundedSAMTeacher = GroundedSAMTeacher(
                dino_config=dino_config,
                dino_ckpt=dino_ckpt,
                sam_ckpt=sam_ckpt,
                device=self.device
            )

        else:
            self.GroundedSAMTeacher = None
        # ---------------- student ----------------
        self.trav_head = TravAdapter(in_ch=256).to(self.device) #256
        self.semantic_module = SemanticModule(in_ch=384, dim=256, heads=4).to(self.device)
        self.student_planner = StudentPlanner().to(self.device)

        self.huber = HuberLoss(delta=0.1)
        if mode == "train":
            self.opt = torch.optim.AdamW(
                list(self.trav_head.parameters()) +
                list(self.semantic_module.parameters()) +
                
                list(self.student_planner.parameters()),
                #list(self.proj.parameters()),  # For dino only setup
                lr=1e-4,
                weight_decay=1e-4
            )
        else: self.opt=None

        
        if mode == "train":
            self.logger = Logger(self.log_dir)
            self._load_resume()
        else:
            self.logger=None
        

        if mode == "train":

            dataset_cfg_path = get_dataset_cfg(train_name)

            with open(dataset_cfg_path, "r") as f:
                data_cfg = yaml.safe_load(f)

            norm_cfg = next(
                t for t in data_cfg["train_pipeline"]
                if t["type"] == "Normalize"
            )

            self.mean = torch.tensor(
                norm_cfg["mean"],
                device=self.device
            ).view(1, 3, 1, 1)

            self.std = torch.tensor(
                norm_cfg["std"],
                device=self.device
            ).view(1, 3, 1, 1)

        else:
            self.mean = torch.tensor(
                [0.485, 0.456, 0.406],
                device=self.device
            ).view(1, 3, 1, 1)

            self.std = torch.tensor(
                [0.229, 0.224, 0.225],
                device=self.device
            ).view(1, 3, 1, 1)

        self.current_goals = None
    # =========================================================
    # helpers
    # =========================================================
    def _denorm(self, img):
        return (img * self.std + self.mean).clamp(0, 1)
    


   

    def _should_save_vis(self):
        return (self.iter % self.vis_interval == 0)

    def sample_goals(self, trav):
        H, W = trav.shape

        # -------- 1. take top region --------
        top_h = int(H * 0.6)

        # -------- 2. valid mask --------
        valid = trav[:top_h, :] >0.3

        ys, xs = np.where(valid)

        # -------- 3. fallback if empty --------
        if len(ys) == 0:
            valid = trav > 0.3
            ys, xs = np.where(valid)

        # -------- 4. still empty → hard fallback --------
        if len(ys) == 0:
            return [(int(H * 0.3), W // 2)] * 1

        # -------- 5. random sampling --------
        goals = []
        for _ in range(1):
            idx = np.random.randint(0, len(ys))
            y = int(ys[idx])
            x = int(xs[idx])
            goals.append((y, x))

        return goals

   
    

    def _load_resume(self):
        resume_path = self.cfg["train"].get("resume_from", None)
        if resume_path is None or not os.path.exists(resume_path):
            self.logger.log("[RESUME] Starting fresh training")
            return

        ckpt = torch.load(resume_path, map_location=self.device)
        self.trav_head.load_state_dict(ckpt["trav_head"])
        self.semantic_module.load_state_dict(ckpt["semantic_module"])
        self.student_planner.load_state_dict(ckpt["student_planner"])
        self.opt.load_state_dict(ckpt["optimizer"])
        self.iter = ckpt.get("iter", 0)
        self.logger.log(f"[RESUME] Loaded from {resume_path}")

    def _save_ckpt(self, final=False):
        ckpt_path = self.ckpt_dir / ("latest.pth" if final else f"iter_{self.iter}.pth")
        torch.save({
            "iter": self.iter,
            "trav_head": self.trav_head.state_dict(),
            "semantic_module": self.semantic_module.state_dict(),
            "student_planner": self.student_planner.state_dict(),
            "optimizer": self.opt.state_dict(),
        }, ckpt_path)
        self.logger.log(f"[CKPT] Saved at iter {self.iter}")

   
   
    def _to_rgb_image(self, img_norm):
        img = self._denorm(img_norm[0:1])[0].permute(1, 2, 0).detach().cpu().numpy()
        img = (img * 255).astype(np.uint8)
        return np.ascontiguousarray(img)

    def _draw_start_goal(self, img, start, goal):
        H, W = img.shape[:2]

        sy = int(np.clip(start[0], 0, 1) * (H - 1))
        sx = int(np.clip(start[1], 0, 1) * (W - 1))

        gy = int(np.clip(goal[0], 0, 1) * (H - 1))
        gx = int(np.clip(goal[1], 0, 1) * (W - 1))

        cv2.circle(img, (sx, sy), 10, (0, 255, 0), -1)   # start green
        cv2.circle(img, (gx, gy), 10, (0, 0, 255), -1)   # goal red
        return img

    def save_trav_map(self, trav, save_path):
        if isinstance(trav, torch.Tensor):
            trav = trav.detach().cpu().numpy()
        trav = np.squeeze(trav)
        trav = np.clip(trav, 0.0, 1.0)
        heat = (trav * 255).astype(np.uint8)
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        cv2.imwrite(save_path, heat)

    def save_cost_vis(self, cost_field, img_norm, save_dir, prefix, goal_idx, goal, start=(1.0, 0.5)):
        os.makedirs(save_dir, exist_ok=True)

        if isinstance(cost_field, torch.Tensor):
            cost_field = cost_field.detach().cpu().numpy()

        cost_field = np.squeeze(cost_field)
        cost_field = np.nan_to_num(cost_field, nan=1.0, posinf=1.0)
        cost_field = np.clip(cost_field, 0.0, 1.0)

        vis = 1.0 - cost_field
        heat = (vis * 255).astype(np.uint8)
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        overlay = np.ascontiguousarray(heat.copy())
        overlay = self._draw_start_goal(overlay, start, goal)

        fname = f"{prefix}_iter_{self.iter}_goal_{goal_idx}.png"
        cv2.imwrite(os.path.join(save_dir, fname), overlay)


    @torch.no_grad()
    def build_val_cache(self):
        print("[INFO] Building VAL cache...")

        os.makedirs(self.val_cache_dir, exist_ok=True)

        idx = 0
        

        for batch in self.val_loader:
            imgs_norm = batch["img"].to(self.device)
            img_paths = batch["path"]

            imgs_raw = self._denorm(imgs_norm)
            imgs_raw_np = (imgs_raw.permute(0,2,3,1).cpu().numpy()*255).astype("uint8")

            # teacher (ONLY HERE)
            _, trav_gts_np, _ = self.GroundedSAMTeacher.predict(imgs_raw_np)

            B = len(trav_gts_np)

            for b in range(B):
                trav = trav_gts_np[b].astype(np.float32)

                
                
                plan = self.planner.plan(trav)
                value = np.asarray(plan["cost_map"][0], dtype=np.float32)
                goal = np.asarray(plan["goals"], dtype=np.float32)   # normalized



                img_name = os.path.splitext(
                    os.path.basename(img_paths[b])
                )[0]

                save_dir = os.path.join(self.val_cache_dir, img_name)
                os.makedirs(save_dir, exist_ok=True)

                np.save(os.path.join(save_dir, "trav.npy"), trav)
                np.save(os.path.join(save_dir, "goal.npy"), goal)
                np.save(os.path.join(save_dir, "value.npy"), value)

                idx += 1

        print("[INFO] VAL cache saved.")

    

    # =========================================================
    # TRAIN STEP
    # =========================================================
    def train_step(self, batch):
        self.trav_head.train()
        self.semantic_module.train()
        self.student_planner.train()

        imgs_norm = batch["img"].to(self.device)
        imgs_raw = self._denorm(imgs_norm)
        imgs_raw_np = (imgs_raw.permute(0, 2, 3, 1).detach().cpu().numpy() * 255).astype(np.uint8)

        B = imgs_raw_np.shape[0]
        G = self.num_goals

        # ---------------- TEACHER ----------------
        
        if self.GroundedSAMTeacher is not None:
            _, trav_gts, feats = self.GroundedSAMTeacher.predict(imgs_raw_np)
        else:
            raise RuntimeError("Teacher is not available in this environment")

        teacher_plans = []
        for b in range(B):
            plan_b = self.planner.plan(trav_gts[b])
            teacher_plans.append(plan_b)

        # ---------------- STUDENT TRAV ----------------
        with torch.no_grad():
            _, _, hr_feats = self.loftup(imgs_norm)
        hr_feats = hr_feats.detach()

        sem_out = self.semantic_module(hr_feats, teacher_regions=feats)
        if isinstance(sem_out, tuple):
            F_proj, sem_feat, _ = sem_out
        else:
            F_proj = sem_out
            sem_feat = F_proj

        trav_gt = torch.from_numpy(trav_gts).float().to(self.device).unsqueeze(1)
        trav_logits = self.trav_head(F_proj, out_size=trav_gt.shape[-2:])  #F_proj
        trav_pred = torch.sigmoid(trav_logits)

        
        costmap = 1.0 - trav_pred

        # ---------------- BUILD TEACHER TARGETS FIRST ----------------
        
        goals_list = []
        teacher_cost_list = []
        

       
        self.current_goals = np.array(
            teacher_plans[0]["goals"], dtype=np.float32
        )

        for b in range(B):
            H, W = trav_gts[b].shape

            
            goals = np.array(teacher_plans[b]["goals"], dtype=np.float32)

            for g in range(G):
                goals_list.append(goals[g])

                teacher_cost_list.append(
                    torch.from_numpy(
                        np.asarray(teacher_plans[b]["cost_map"][g], dtype=np.float32)
                    ).float().to(self.device)
                )

               
        goals = torch.from_numpy(np.stack(goals_list)).float().to(self.device)
        teacher_cost = torch.stack(teacher_cost_list, dim=0).unsqueeze(1)                        
                       
       

        costmap_rep = costmap.repeat_interleave(G, dim=0)                                         
        

        start=(H - 1, W // 2)

        sy = start[0] / max(H - 1, 1)
        sx = start[1] / max(W - 1, 1)

        BG = costmap_rep.shape[0]

        start_points = torch.tensor(
            [[sy, sx]],
            device=self.device,
            dtype=costmap_rep.dtype
        ).repeat(BG, 1)  
        

        # ---------------- STUDENT PLANNER ----------------
        cost_pred = self.student_planner(
            cost_map=costmap_rep,
            goal=goals,
           start=start_points)
           
            
            

       

        # ---------------- LOSSES ----------------
        
        # cost loss
        L_cost = F.smooth_l1_loss(cost_pred, teacher_cost, reduction="none").mean()
        loss_pc= 2.0*L_cost
        loss_trav = self.huber(trav_pred, trav_gt)
        L_sem = semantic_alignment_loss(sem_feat, feats)
        loss = (
            loss_trav +
            0.35 * L_sem +
            0.5 * loss_pc
            )

        # ---------------- BACKWARD ----------------
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student_planner.parameters(), max_norm=1.0)
        self.opt.step()

        # ---------------- VISUALIZATION ----------------
        if self._should_save_vis():
            vis_img = imgs_norm[0:1]
            teacher_plan = teacher_plans[0]

            rgb = self._to_rgb_image(vis_img)

            cv2.imwrite(
                os.path.join(
                    self.rgb_dir,
                    f"rgb_iter_{self.iter}.png"
                ),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            )

            self.save_trav_map(
                trav_gts[0],
                os.path.join(self.train_teacher_dir, "trav_gt", f"trav_gt_iter_{self.iter}.png")
            )
            self.save_trav_map(
                trav_pred[0],
                os.path.join(self.train_student_dir, "trav_pred", f"trav_pred_iter_{self.iter}.png")
            )

            for g_idx in range(G):
                goal_norm = self.current_goals[g_idx]

                # teacher cost
                self.save_cost_vis(
                    teacher_plan["cost_map"][g_idx],
                    vis_img,
                    os.path.join(self.train_teacher_dir, "cost"),
                    "cost_t",
                    g_idx,
                    goal=goal_norm,
                    start=(1.0, 0.5)
                )

               

                
               
                # student index for first image
                s_idx = g_idx

                # student cost
                self.save_cost_vis(
                    cost_pred[s_idx, 0],
                    vis_img,
                    os.path.join(self.train_student_dir, "cost"),
                    "cost_s",
                    g_idx,
                    goal=goal_norm,
                    start=(1.0, 0.5)
                )

        # ---------------- METRICS ----------------
        train_metrics = compute_metrics(trav_pred, trav_gt)
        value_metrics = compute_value_train_metrics(cost_pred, teacher_cost)
        train_metrics.update(value_metrics)
        train_metrics.update({
            
            "L_cost": float(L_cost.item()),
            "L_sem": float(L_sem.item()),
            "loss_trav": float(loss_trav.item()),
            "loss": float(loss.item()),
        })


        return loss.item(), train_metrics

   
    @torch.no_grad()
    def save_val_visuals(self, imgs_norm, trav_pred, prefix="val"):
        val_vis_dir = os.path.join(
            self.vis_dir,
            "val"
        )

        os.makedirs(val_vis_dir, exist_ok=True)

        self.save_trav_map(
            trav_pred[0],
            os.path.join(
                val_vis_dir,
                f"{prefix}_trav_pred_iter_{self.iter}.png"
            )
        )
    @torch.no_grad()
    def save_inference_visuals(self, imgs_norm, trav_pred, prefix="infer"):
        infer_vis_dir = os.path.join(
            self.vis_dir,
            "inference"
        )

        os.makedirs(infer_vis_dir, exist_ok=True)

        self.save_trav_map(
            trav_pred[0],
            os.path.join(
                infer_vis_dir,
                f"{prefix}_trav_pred_iter_{self.iter}.png"
            )
        )

    

    # =========================================================
    # RUN
    # =========================================================
    def run(self):
        VAL_INTERVAL = self.cfg["train"].get("eval_interval",10000)

        while self.iter < self.max_iters:
            batch = next(self.data_iter)
            self.iter += 1

            loss, train_metrics = self.train_step(batch)

            if self.iter % self.cfg["train"].get("save_interval", 5000) == 0:
                self._save_ckpt()

            if self.iter % self.cfg["train"].get("log_interval", 100) == 0:
                eta = self.time_tracker.get_eta(self.iter)
                msg = (
                    f"Iter {self.iter} | "
                    f"Loss {loss:.4f} | "
                    f"L_trav {train_metrics.get('loss_trav', 0):.4f} | "
                    
                    f"L_cost {train_metrics.get('L_cost', 0):.4f} | "
                    f"L_sem {train_metrics.get('L_sem', 0):.4f} | "
                    f"ETA {eta}"
                )
                self.logger.log(msg)

            if self.iter % VAL_INTERVAL == 0:
                val_metrics = evaluate_with_cache(self, self.val_loader, self.device)
                self.logger.log(build_val_msg(self.iter, val_metrics))

        self._save_ckpt(final=True)
        self.logger.log("Training Finished Successfully")
        self.logger.close()