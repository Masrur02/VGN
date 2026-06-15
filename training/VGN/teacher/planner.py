
import numpy as np
import cv2
import heapq
import math


class ValueFunction:

    def __init__(self,
                 num_goals=1,
                 trav_thresh=0.3,
                 inflation_radius=2,
                 seed=0,
                 cost_map_scale=8,
                 alpha=1.0,
                 beta=4.0,
                 obstacle_thresh=0.7,
                 K=60):

        self.num_goals = num_goals
        self.thresh = trav_thresh
        self.inflation_radius = inflation_radius
        self.K = K
        self.alpha = alpha
        self.beta = beta
        self.obstacle_thresh = obstacle_thresh

        self.step_cost = np.array(
            [1.0, math.sqrt(2), 1.0, math.sqrt(2),
             1.0, math.sqrt(2), 1.0, math.sqrt(2)],
            dtype=np.float32
        )

        self.rng = np.random.default_rng(seed)
        self.cost_map_scale = max(1, int(cost_map_scale))

        self.dirs = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]

        self.dir_y = np.array([-1,-1,0,1,1,1,0,-1], dtype=np.int32)
        self.dir_x = np.array([0,1,1,1,0,-1,-1,-1], dtype=np.int32)

    # ------------------------------------------------------------
    # OBSTACLE INFLATION
    # ------------------------------------------------------------
    def inflate_obstacles(self, trav):
        blocked = (trav <= self.thresh).astype(np.uint8)

        if self.inflation_radius > 0:
            k = 2 * self.inflation_radius + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            blocked = cv2.dilate(blocked, kernel)

        out = trav.copy()
        out[blocked > 0] = 0.0
        return out

    # ------------------------------------------------------------
    # GOAL SAMPLING
    # ------------------------------------------------------------
    def sample_goals(self, trav):
        H, W = trav.shape

        # -------- 1. take top region --------
        top_h = int(H * 0.6)

        # -------- 2. valid mask --------
        valid = trav[:top_h, :] > self.thresh

        ys, xs = np.where(valid)

        # -------- 3. fallback if empty --------
        if len(ys) == 0:
            valid = trav > self.thresh
            ys, xs = np.where(valid)

        # -------- 4. still empty → hard fallback --------
        if len(ys) == 0:
            return [(int(H * 0.3), W // 2)] * self.num_goals

        # -------- 5. random sampling --------
        goals = []
        for _ in range(self.num_goals):
            idx = np.random.randint(0, len(ys))
            y = int(ys[idx])
            x = int(xs[idx])
            goals.append((y, x))
        goals = goals[:self.num_goals]

        return goals
    # ------------------------------------------------------------
    # DIJKSTRA COST-TO-GO
    # ------------------------------------------------------------
    def _compute_cost_core(self, trav, goal):

        H, W = trav.shape
        gy, gx = goal

        dist = np.full((H, W), np.inf, dtype=np.float32)
        visited = np.zeros((H, W), dtype=np.uint8)

        pq = []
        dist[gy, gx] = 0.0
        heapq.heappush(pq, (0.0, gy, gx))

        while pq:
            cur_d, y, x = heapq.heappop(pq)

            if visited[y, x]:
                continue
            visited[y, x] = 1

            for k in range(8):
                ny = y + self.dir_y[k]
                nx = x + self.dir_x[k]

                if ny < 0 or ny >= H or nx < 0 or nx >= W:
                    continue

                if trav[ny, nx] <= self.thresh:
                    continue

                step = self.step_cost[k]
                t = float(trav[ny, nx])
                penalty = (1.0 - t) ** 2

                new_d = cur_d + self.alpha * step + self.beta * penalty

                if new_d < dist[ny, nx]:
                    dist[ny, nx] = new_d
                    heapq.heappush(pq, (new_d, ny, nx))

        finite = np.isfinite(dist)
        if finite.any():
            mx = dist[finite].max()
            mn = dist[finite].min()
            dist[~finite] = mx
            dist = (dist - mn) / (mx - mn + 1e-6)
        else:
            dist[:] = 0.0

        return dist.astype(np.float32)

    def _compute_fast_cost(self, trav, goal):

        H, W = trav.shape
        s = self.cost_map_scale

        if s <= 1:
            return self._compute_cost_core(trav, goal)

        Hs, Ws = H // s, W // s
        trav_small = cv2.resize(trav, (Ws, Hs), interpolation=cv2.INTER_AREA)

        gy, gx = goal
        gy_s, gx_s = int(gy/s), int(gx/s)

        dist_small = self._compute_cost_core(trav_small, (gy_s, gx_s))
        dist = cv2.resize(dist_small, (W, H), interpolation=cv2.INTER_LINEAR)

        dist[trav <= self.thresh] = 1.0
        dist = dist / (dist.max() + 1e-6)

        return dist.astype(np.float32)

    # ------------------------------------------------------------
    # VALUE-BASED A* + HISTORY
    # ------------------------------------------------------------
    

   

   

    # ------------------------------------------------------------
    # MAIN PLAN
    # ------------------------------------------------------------
    def plan(self, trav_map):

        trav_map = np.asarray(trav_map, dtype=np.float32)
        H, W = trav_map.shape

        start = (H - 1, W // 2)

        # inflate obstacles
        trav = self.inflate_obstacles(trav_map)

        # sample goals
        goals = self.sample_goals(trav)

       
        cost_list = []
        goal_list = []

        for goal in goals:

            # cost-to-go map
            cost = self._compute_fast_cost(trav, goal)

           
            g = np.array([goal[0] / H, goal[1] / W], dtype=np.float32)

           
            cost_list.append(cost.astype(np.float32))
            goal_list.append(g)

        
        cost_map = np.stack(cost_list, axis=0)  # [G,H,W]
        goals = np.stack(goal_list, axis=0)     # [G,2]

        return {
           
            "cost_map": cost_map,   # 🔥 planning signal
            "goals": goals          # 🔥 goal constraint
        }