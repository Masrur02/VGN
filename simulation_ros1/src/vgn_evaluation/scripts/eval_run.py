#!/usr/bin/env python3

import os
import csv
import math
import rospy
import numpy as np

from collections import deque

from gazebo_msgs.msg import ContactsState

from geometry_msgs.msg import (
    PointStamped,
    PoseStamped,
    TwistStamped
)

from nav_msgs.msg import Odometry


# ============================================================
# Utils
# ============================================================

def yaw_to_quaternion(yaw):

    return (
        0.0,
        0.0,
        math.sin(yaw / 2.0),
        math.cos(yaw / 2.0)
    )


def quaternion_to_yaw(q):

    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    )


def dist2d(a, b):

    return np.linalg.norm(
        np.array(a[:2]) -
        np.array(b[:2])
    )


# ============================================================
# Evaluation Runner
# ============================================================

class EvalRunner:

    def __init__(self):

        rospy.init_node(
            "eval_runner"
        )

        # ====================================================
        # Parameters
        # ====================================================

        self.csv_file = rospy.get_param(
            "~pairs_csv"
        )

        self.output_csv = rospy.get_param(
            "~output_csv"
        )

        # -1 means run all episodes.
        self.num_episodes = rospy.get_param(
            "~num_episodes",
            -1
        )

        self.max_episode_time = rospy.get_param(
            "~episode_time",
            300.0
        )

        self.goal_threshold = rospy.get_param(
            "~goal_threshold",
            0.5
        )

        self.stuck_window = rospy.get_param(
            "~stuck_window",
            10.0
        )

        self.stuck_distance = rospy.get_param(
            "~stuck_distance",
            0.2
        )

        self.stop_speed_threshold = rospy.get_param(
            "~stop_speed_threshold",
            0.05
        )

        self.reset_wait_time = rospy.get_param(
            "~reset_wait_time",
            2.0
        )

        self.inter_episode_wait = rospy.get_param(
            "~inter_episode_wait",
            1.0
        )


        # ====================================================
        # Topics
        # ====================================================

        self.odom_topic = rospy.get_param(
            "~odom_topic",
            "/state_estimation"
        )

        self.goal_topic = rospy.get_param(
            "~goal_topic",
            "/way_point"
        )

        self.pose_topic = rospy.get_param(
            "~set_pose_topic",
            "/vehicle_simulator/set_pose"
        )

        self.cmd_vel_topic = rospy.get_param(
            "~cmd_vel_topic",
            "/cmd_vel"
        )

        self.collision_topic = rospy.get_param(
            "~collision_topic",
            "/collision"
        )


        # ====================================================
        # Publishers
        # ====================================================

        self.goal_pub = rospy.Publisher(
            self.goal_topic,
            PointStamped,
            queue_size=1,
            latch=True
        )

        self.pose_pub = rospy.Publisher(
            self.pose_topic,
            PoseStamped,
            queue_size=1
        )

        self.cmd_pub = rospy.Publisher(
            self.cmd_vel_topic,
            TwistStamped,
            queue_size=1
        )


        # ====================================================
        # Subscribers
        # ====================================================

        rospy.Subscriber(
            self.odom_topic,
            Odometry,
            self.odom_callback,
            queue_size=20
        )

        rospy.Subscriber(
            self.collision_topic,
            ContactsState,
            self.collision_callback,
            queue_size=20
        )


        # ====================================================
        # Runtime state
        # ====================================================

        self.position = None
        self.robot_yaw = None

        self.collision = False

        # Collision messages while teleport/reset is happening
        # must not end an episode.
        self.active_episode = False

        self.traj = []
        self.timestamps = []
        self.yaw_history = []

        self.stuck_history = deque()


        # ====================================================
        # Load episodes
        # ====================================================

        self.load_pairs()

        if self.num_episodes > 0:

            self.episodes = self.episodes[
                :self.num_episodes
            ]

        rospy.loginfo(
            "Will run %d episodes",
            len(self.episodes)
        )


        # ====================================================
        # Output CSV
        # ====================================================

        self.init_output()


        rospy.loginfo("=" * 70)

        rospy.loginfo(
            "Evaluation runner initialized"
        )

        rospy.loginfo(
            "Pairs CSV       : %s",
            self.csv_file
        )

        rospy.loginfo(
            "Output CSV      : %s",
            self.output_csv
        )

        rospy.loginfo(
            "Collision topic : %s",
            self.collision_topic
        )

        rospy.loginfo(
            "Episode time    : %.1f sec",
            self.max_episode_time
        )

        rospy.loginfo(
            "Goal threshold  : %.2f m",
            self.goal_threshold
        )

        rospy.loginfo("=" * 70)


    # ========================================================
    # Callbacks
    # ========================================================

    def odom_callback(self, msg):

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        self.position = np.array(
            [
                p.x,
                p.y,
                p.z
            ],
            dtype=float
        )

        self.robot_yaw = quaternion_to_yaw(
            q
        )


    def collision_callback(self, msg):
        """
        /collision is gazebo_msgs/ContactsState.

        If msg.states contains at least one contact while an
        episode is active, count it as collision.
        """

        if not self.active_episode:
            return

        if len(msg.states) > 0:

            if not self.collision:

                rospy.logwarn(
                    "[COLLISION] Gazebo contact detected"
                )

                # Helpful debug:
                try:

                    state = msg.states[0]

                    rospy.logwarn(
                        "[COLLISION] %s <-> %s",
                        state.collision1_name,
                        state.collision2_name
                    )

                except Exception:
                    pass

            self.collision = True


    # ========================================================
    # Load CSV
    # ========================================================

    def load_pairs(self):

        self.episodes = []

        if not os.path.exists(
            self.csv_file
        ):

            raise FileNotFoundError(
                "Pairs CSV not found: {}".format(
                    self.csv_file
                )
            )

        with open(
            self.csv_file,
            "r"
        ) as f:

            reader = csv.DictReader(f)

            for row in reader:

                sx = float(
                    row["start_x"]
                )

                sy = float(
                    row["start_y"]
                )

                sz = float(
                    row.get(
                        "start_z",
                        0.1
                    )
                )

                gx = float(
                    row["goal_x"]
                )

                gy = float(
                    row["goal_y"]
                )

                gz = float(
                    row.get(
                        "goal_z",
                        0.0
                    )
                )

                shortest_default = math.hypot(
                    gx - sx,
                    gy - sy
                )

                shortest = float(
                    row.get(
                        "shortest_path",
                        shortest_default
                    )
                )

                self.episodes.append({

                    "id":
                        int(
                            row["episode_id"]
                        ),

                    "start":
                        np.array(
                            [
                                sx,
                                sy,
                                sz
                            ],
                            dtype=float
                        ),

                    "yaw":
                        float(
                            row["start_yaw"]
                        ),

                    "goal":
                        np.array(
                            [
                                gx,
                                gy,
                                gz
                            ],
                            dtype=float
                        ),

                    "shortest":
                        shortest
                })

        rospy.loginfo(
            "Loaded %d episodes from CSV",
            len(self.episodes)
        )


    # ========================================================
    # Output CSV
    # ========================================================

    def init_output(self):

        output_dir = os.path.dirname(
            self.output_csv
        )

        if output_dir:

            os.makedirs(
                output_dir,
                exist_ok=True
            )

        with open(
            self.output_csv,
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "episode_id",
                "status",

                "success",
                "collision",
                "stuck",
                "timeout",

                "start_x",
                "start_y",
                "start_z",
                "start_yaw",

                "goal_x",
                "goal_y",
                "goal_z",

                "duration",

                "path_length",
                "shortest_path",
                "spl",

                "mean_speed",
                "max_speed",

                "mean_acc",
                "max_acc",

                "mean_jerk",
                "max_jerk",

                "mean_yaw_rate",
                "max_yaw_rate",

                "num_stops"
            ])


    # ========================================================
    # Robot reset/control
    # ========================================================

    def reset_robot(
        self,
        start,
        yaw
    ):

        msg = PoseStamped()

        msg.header.frame_id = "map"

        msg.pose.position.x = float(
            start[0]
        )

        msg.pose.position.y = float(
            start[1]
        )

        msg.pose.position.z = float(
            start[2]
        )

        qx, qy, qz, qw = yaw_to_quaternion(
            yaw
        )

        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw

        for _ in range(5):

            msg.header.stamp = rospy.Time.now()

            self.pose_pub.publish(
                msg
            )

            rospy.sleep(0.1)


    def stop_robot(self):

        msg = TwistStamped()

        msg.header.frame_id = "base_link"

        msg.twist.linear.x = 0.0
        msg.twist.linear.y = 0.0
        msg.twist.linear.z = 0.0

        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = 0.0

        for _ in range(5):

            msg.header.stamp = rospy.Time.now()

            self.cmd_pub.publish(
                msg
            )

            rospy.sleep(0.05)


    def publish_goal(
        self,
        goal
    ):

        msg = PointStamped()

        msg.header.frame_id = "map"

        msg.point.x = float(
            goal[0]
        )

        msg.point.y = float(
            goal[1]
        )

        msg.point.z = float(
            goal[2]
        )

        for _ in range(5):

            msg.header.stamp = rospy.Time.now()

            self.goal_pub.publish(
                msg
            )

            rospy.sleep(0.1)


    # ========================================================
    # Metrics
    # ========================================================

    def path_length(self):

        if len(
            self.traj
        ) < 2:

            return 0.0

        positions = np.asarray(
            self.traj,
            dtype=float
        )

        dp = np.diff(
            positions[:, :2],
            axis=0
        )

        lengths = np.linalg.norm(
            dp,
            axis=1
        )

        return float(
            np.sum(lengths)
        )


    def motion_metrics(self):

        # Returns:
        #
        # mean_speed
        # max_speed
        # mean_acc
        # max_acc
        # mean_jerk
        # max_jerk
        # mean_yaw_rate
        # max_yaw_rate
        # num_stops

        if len(
            self.traj
        ) < 5:

            return (
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0
            )

        positions = np.asarray(
            self.traj,
            dtype=float
        )

        times = np.asarray(
            self.timestamps,
            dtype=float
        )

        yaws = np.asarray(
            self.yaw_history,
            dtype=float
        )

        # ----------------------------------------------------
        # Velocity
        # ----------------------------------------------------

        dt = np.diff(
            times
        )

        dp = np.diff(
            positions[:, :2],
            axis=0
        )

        valid = dt > 1e-4

        dt = dt[valid]
        dp = dp[valid]

        if len(dt) < 3:

            return (
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0
            )

        velocity = (
            dp /
            dt[:, None]
        )

        speed = np.linalg.norm(
            velocity,
            axis=1
        )

        mean_speed = float(
            np.mean(speed)
        )

        max_speed = float(
            np.max(speed)
        )

        # ----------------------------------------------------
        # Acceleration
        # ----------------------------------------------------

        if len(
            velocity
        ) >= 2:

            dv = np.diff(
                velocity,
                axis=0
            )

            dt_acc = (
                dt[:-1] +
                dt[1:]
            ) * 0.5

            valid_acc = (
                dt_acc > 1e-4
            )

            if np.any(
                valid_acc
            ):

                acc = (
                    dv[valid_acc] /
                    dt_acc[
                        valid_acc,
                        None
                    ]
                )

                acc_mag = np.linalg.norm(
                    acc,
                    axis=1
                )

                mean_acc = float(
                    np.mean(
                        acc_mag
                    )
                )

                max_acc = float(
                    np.max(
                        acc_mag
                    )
                )

            else:

                acc = np.empty(
                    (0, 2)
                )

                acc_mag = np.array([])

                mean_acc = 0.0
                max_acc = 0.0

        else:

            acc = np.empty(
                (0, 2)
            )

            acc_mag = np.array([])

            mean_acc = 0.0
            max_acc = 0.0

        # ----------------------------------------------------
        # Jerk
        # ----------------------------------------------------

        mean_jerk = 0.0
        max_jerk = 0.0

        if len(
            acc
        ) >= 2:

            da = np.diff(
                acc,
                axis=0
            )

            # approximate timing between acceleration samples
            jerk_dt = np.mean(
                dt
            )

            if jerk_dt > 1e-4:

                jerk = (
                    da /
                    jerk_dt
                )

                jerk_mag = np.linalg.norm(
                    jerk,
                    axis=1
                )

                if len(
                    jerk_mag
                ) > 0:

                    mean_jerk = float(
                        np.mean(
                            jerk_mag
                        )
                    )

                    max_jerk = float(
                        np.max(
                            jerk_mag
                        )
                    )

        # ----------------------------------------------------
        # Yaw rate
        #
        # Computed from the robot orientation reported by
        # /state_estimation, so in-place rotations are included.
        # ----------------------------------------------------

        mean_yaw_rate = 0.0
        max_yaw_rate = 0.0

        if (
            len(yaws) == len(times)
            and len(yaws) >= 2
        ):

            unwrapped_yaw = np.unwrap(
                yaws
            )

            yaw_dt = np.diff(
                times
            )

            dyaw = np.diff(
                unwrapped_yaw
            )

            valid_yaw = (
                yaw_dt > 1e-4
            )

            if np.any(
                valid_yaw
            ):

                yaw_rate = (
                    dyaw[valid_yaw]
                    /
                    yaw_dt[valid_yaw]
                )

                abs_yaw_rate = np.abs(
                    yaw_rate
                )

                mean_yaw_rate = float(
                    np.mean(
                        abs_yaw_rate
                    )
                )

                max_yaw_rate = float(
                    np.max(
                        abs_yaw_rate
                    )
                )

        # ----------------------------------------------------
        # Stop count
        #
        # Count stop EVENTS rather than number of samples.
        # ----------------------------------------------------

        stopped = (
            speed <
            self.stop_speed_threshold
        )

        num_stops = 0

        previously_stopped = False

        for s in stopped:

            if (
                s
                and
                not previously_stopped
            ):

                num_stops += 1

            previously_stopped = bool(
                s
            )

        return (
            mean_speed,
            max_speed,

            mean_acc,
            max_acc,

            mean_jerk,
            max_jerk,

            mean_yaw_rate,
            max_yaw_rate,

            int(num_stops)
        )


    # ========================================================
    # Stuck detection
    # ========================================================

    def check_stuck(self):

        if len(
            self.stuck_history
        ) < 2:

            return False

        t0, p0 = (
            self.stuck_history[0]
        )

        t1, p1 = (
            self.stuck_history[-1]
        )

        elapsed = (
            t1 -
            t0
        )

        # Need approximately a full window before declaring stuck.
        if elapsed < (
            self.stuck_window *
            0.95
        ):

            return False

        movement = dist2d(
            p0,
            p1
        )

        if (
            movement <
            self.stuck_distance
        ):

            rospy.logwarn(
                "[STUCK] Robot moved %.3f m "
                "during %.2f sec",
                movement,
                elapsed
            )

            return True

        return False


    # ========================================================
    # Save result
    # ========================================================

    def save_result(
        self,
        ep,
        status,
        duration
    ):

        success = int(
            status == "SUCCESS"
        )

        collision = int(
            status == "COLLISION"
        )

        stuck = int(
            status == "STUCK"
        )

        timeout = int(
            status == "TIMEOUT"
        )

        length = self.path_length()

        spl = 0.0

        if success:

            spl = (
                ep["shortest"] /
                max(
                    length,
                    ep["shortest"],
                    1e-6
                )
            )

        (
            mean_speed,
            max_speed,

            mean_acc,
            max_acc,

            mean_jerk,
            max_jerk,

            mean_yaw_rate,
            max_yaw_rate,

            num_stops
        ) = self.motion_metrics()

        with open(
            self.output_csv,
            "a",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([

                ep["id"],
                status,

                success,
                collision,
                stuck,
                timeout,

                ep["start"][0],
                ep["start"][1],
                ep["start"][2],
                ep["yaw"],

                ep["goal"][0],
                ep["goal"][1],
                ep["goal"][2],

                duration,

                length,
                ep["shortest"],
                spl,

                mean_speed,
                max_speed,

                mean_acc,
                max_acc,

                mean_jerk,
                max_jerk,

                mean_yaw_rate,
                max_yaw_rate,

                num_stops
            ])

        rospy.loginfo(
            "[RESULT] episode=%d "
            "status=%s "
            "time=%.2f "
            "path=%.2f "
            "SPL=%.3f",
            ep["id"],
            status,
            duration,
            length,
            spl
        )


    # ========================================================
    # Run one episode
    # ========================================================

    def run_episode(
        self,
        ep
    ):

        rospy.loginfo("")
        rospy.loginfo(
            "=" * 70
        )

        rospy.loginfo(
            "Starting episode %d",
            ep["id"]
        )

        rospy.loginfo(
            "Start = (%.2f, %.2f, %.2f), yaw=%.3f",
            ep["start"][0],
            ep["start"][1],
            ep["start"][2],
            ep["yaw"]
        )

        rospy.loginfo(
            "Goal  = (%.2f, %.2f, %.2f)",
            ep["goal"][0],
            ep["goal"][1],
            ep["goal"][2]
        )

        rospy.loginfo(
            "Shortest path = %.2f m",
            ep["shortest"]
        )

        rospy.loginfo(
            "=" * 70
        )


        # ----------------------------------------------------
        # Disable episode collision tracking during reset.
        # ----------------------------------------------------

        self.active_episode = False

        self.stop_robot()

        self.reset_robot(
            ep["start"],
            ep["yaw"]
        )

        rospy.sleep(
            self.reset_wait_time
        )

        # Stop again after teleport/reset.
        self.stop_robot()


        # ----------------------------------------------------
        # Reset metric buffers
        # ----------------------------------------------------

        self.traj = []
        self.timestamps = []
        self.yaw_history = []

        self.stuck_history.clear()

        # Clear any collision event caused by teleport/reset.
        self.collision = False


        # ----------------------------------------------------
        # Publish goal
        # ----------------------------------------------------

        self.publish_goal(
            ep["goal"]
        )


        # ----------------------------------------------------
        # Begin episode
        # ----------------------------------------------------

        self.active_episode = True

        start_time = (
            rospy.Time.now().to_sec()
        )

        status = "UNKNOWN"

        rate = rospy.Rate(20)


        # ====================================================
        # Episode loop
        # ====================================================

        while not rospy.is_shutdown():

            now = (
                rospy.Time.now().to_sec()
            )

            duration = (
                now -
                start_time
            )


            # ------------------------------------------------
            # Save current trajectory
            # ------------------------------------------------

            if self.position is not None:

                current = (
                    self.position.copy()
                )

                self.traj.append(
                    current
                )

                self.timestamps.append(
                    now
                )

                # Save the actual robot orientation for yaw-rate
                # and smoothness metrics.
                if self.robot_yaw is None:
                    self.yaw_history.append(
                        0.0
                    )
                else:
                    self.yaw_history.append(
                        float(self.robot_yaw)
                    )

                self.stuck_history.append(
                    (
                        now,
                        current
                    )
                )

                # Keep approximately stuck_window seconds.
                while self.stuck_history:

                    old_time = (
                        self.stuck_history[0][0]
                    )

                    if (
                        now -
                        old_time
                        >
                        self.stuck_window
                    ):

                        self.stuck_history.popleft()

                    else:

                        break


            # ------------------------------------------------
            # 1. COLLISION
            #
            # Check before success.
            # ------------------------------------------------

            if self.collision:

                status = "COLLISION"

                rospy.logwarn(
                    "Episode %d COLLISION",
                    ep["id"]
                )

                break


            # ------------------------------------------------
            # 2. GOAL SUCCESS
            # ------------------------------------------------

            if self.position is not None:

                goal_distance = dist2d(
                    self.position,
                    ep["goal"]
                )

                rospy.loginfo_throttle(
                    2.0,
                    "[Episode %d] time=%.1f sec | "
                    "goal_distance=%.2f m",
                    ep["id"],
                    duration,
                    goal_distance
                )

                if (
                    goal_distance <
                    self.goal_threshold
                ):

                    status = "SUCCESS"

                    rospy.loginfo(
                        "Episode %d SUCCESS | "
                        "goal_distance=%.3f m",
                        ep["id"],
                        goal_distance
                    )

                    break


            # ------------------------------------------------
            # 3. EARLY STUCK
            # ------------------------------------------------

            if self.check_stuck():

                status = "STUCK"

                rospy.logwarn(
                    "Episode %d STUCK",
                    ep["id"]
                )

                break


            # ------------------------------------------------
            # 4. TIMEOUT
            # ------------------------------------------------

            if (
                duration >=
                self.max_episode_time
            ):

                status = "TIMEOUT"

                rospy.logwarn(
                    "Episode %d TIMEOUT after %.1f sec",
                    ep["id"],
                    self.max_episode_time
                )

                break


            rate.sleep()


        # ====================================================
        # Episode finished
        # ====================================================

        self.active_episode = False

        final_duration = (
            rospy.Time.now().to_sec()
            -
            start_time
        )

        self.stop_robot()

        self.save_result(
            ep,
            status,
            final_duration
        )

        rospy.loginfo(
            "Episode %d finished: %s",
            ep["id"],
            status
        )

        rospy.sleep(
            self.inter_episode_wait
        )


    # ========================================================
    # Run all
    # ========================================================

    def run(self):

        rospy.loginfo(
            "Waiting for odometry..."
        )

        rate = rospy.Rate(20)

        while (
            not rospy.is_shutdown()
            and
            self.position is None
        ):

            rate.sleep()

        rospy.loginfo(
            "Odometry received."
        )

        rospy.loginfo(
            "Starting evaluation with %d episodes",
            len(self.episodes)
        )

        for ep in self.episodes:

            if rospy.is_shutdown():
                break

            self.run_episode(
                ep
            )

        rospy.loginfo(
            "=" * 70
        )

        rospy.loginfo(
            "Evaluation completed."
        )

        rospy.loginfo(
            "Results saved to: %s",
            self.output_csv
        )

        rospy.loginfo(
            "=" * 70
        )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    try:

        node = EvalRunner()

        node.run()

    except rospy.ROSInterruptException:

        pass