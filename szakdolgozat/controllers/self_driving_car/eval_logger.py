"""Szimulációs mérés- és CSV-naplózó modul a Webots–SUMO rendszer kiértékeléséhez.

Minden futás eseményeit az `eval_results/eval_events.csv`, a futás végi
összesítő mutatókat pedig az `eval_results/eval_summary.csv` állományba rögzíti.
"""

import atexit
import csv
import json
import math
import os
from datetime import datetime


SUMMARY_FIELDS = [
    "timestamp",
    "run_id",
    "scenario",
    "seed",
    "lidar_stop_m",
    "sim_duration_s",
    "distance_traveled_m",
    "run_success",
    "collisions_total",
    "collisions_vehicle",
    "collisions_static_stuck",
    "stop_events",
    "stop_error_mean_m",
    "stop_error_abs_mean_m",
    "stop_error_max_abs_m",
    "stop_overshoots",
    "red_light_stops",
    "red_light_violations",
    "left_turns_total",
    "left_turns_ok",
    "left_turns_blocked",
    "right_turns_total",
    "right_turns_ok",
    "right_turns_blocked",
    "lane_changes_done",
    "lane_changes_left_done",
    "lane_changes_right_done",
    "lane_changes_aborted",
    "lane_changes_cancelled",
    "lidar_stops_real",
    "lidar_stops_false",
]

EVENT_FIELDS = [
    "run_id",
    "scenario",
    "seed",
    "lidar_stop_m",
    "sim_time_s",
    "event_type",
    "detail",
    "value_m",
    "ego_x",
    "ego_y",
    "speed_kmh",
]


class SimulationEvaluator:
    """Rögzített seedes, reprodukálható szimulációs mérések gyűjtése CSV-be."""

    def __init__(
        self,
        seed=1,
        lidar_stop_m=3.0,
        scenario="vegyes_forgalom",
        max_sim_time_s=120.0,
        output_dir=None,
        priority_snapshot_path=None,
        stop_junction_pos=(-45.0, 45.0),
        stop_center_offset_m=14.35,
    ):
        self.seed = int(seed)
        self.lidar_stop_m = float(lidar_stop_m)
        self.scenario = str(scenario)
        self.max_sim_time_s = float(max_sim_time_s)
        self.stop_junction_pos = stop_junction_pos
        self.stop_center_offset_m = float(stop_center_offset_m)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.output_dir = output_dir or os.path.join(base_dir, "eval_results")
        os.makedirs(self.output_dir, exist_ok=True)
        self.summary_csv = os.path.join(self.output_dir, "eval_summary.csv")
        self.events_csv = os.path.join(self.output_dir, "eval_events.csv")

        self.priority_snapshot_path = priority_snapshot_path or os.path.join(
            os.path.dirname(base_dir), "priority_traffic.json"
        )

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{self.scenario}_s{self.seed}_L{self.lidar_stop_m:.0f}m_{ts}"

        # Futási mérőszámok
        self.sim_time_s = 0.0
        self.distance_traveled_m = 0.0
        self._last_xy = None

        self.collisions_vehicle = 0
        self.collisions_static_stuck = 0
        self._last_veh_collision_t = -1e9
        self._stuck_seconds = 0.0
        self._last_stuck_event_t = -1e9

        self.stop_errors_m = []
        self.stop_overshoots = 0
        self._prev_priority_state = "IDLE"

        self.red_light_stops = 0
        self.red_light_violations = 0
        self._light_approach_active = False
        self._light_stop_logged = False
        self._light_violation_logged = False

        self.left_turns_ok = 0
        self.left_turns_blocked = 0
        self._prev_left_phase = None

        self.right_turns_ok = 0
        self.right_turns_blocked = 0
        self._prev_right_phase = None

        self.lane_changes_left_done = 0
        self.lane_changes_right_done = 0
        self.lane_changes_aborted = 0
        self.lane_changes_cancelled = 0
        self._prev_lc_state = "IDLE"
        self._lc_saw_abort = False
        self._active_lc_dir = None

        self.lidar_stops_real = 0
        self.lidar_stops_false = 0
        self._prev_lidar_brake = False
        self._last_lidar_event_t = -1e9

        self._saved_final = False
        self._time_limit_notified = False

        self._ensure_headers()
        atexit.register(self.finalize)
        print(
            f"[EVAL] Meres elinditva: run_id={self.run_id} | seed={self.seed} | "
            f"LiDAR STOP={self.lidar_stop_m:.1f} m | celido={self.max_sim_time_s:.0f} s",
            flush=True,
        )

    def _ensure_headers(self):
        if not os.path.exists(self.summary_csv):
            with open(self.summary_csv, "w", newline="", encoding="utf-8-sig") as f:
                csv.DictWriter(f, fieldnames=SUMMARY_FIELDS).writeheader()
        if not os.path.exists(self.events_csv):
            with open(self.events_csv, "w", newline="", encoding="utf-8-sig") as f:
                csv.DictWriter(f, fieldnames=EVENT_FIELDS).writeheader()

    def _log_event(self, event_type, detail, x, y, speed_kmh, value_m=""):
        row = {
            "run_id": self.run_id,
            "scenario": self.scenario,
            "seed": self.seed,
            "lidar_stop_m": f"{self.lidar_stop_m:.1f}",
            "sim_time_s": f"{self.sim_time_s:.2f}",
            "event_type": event_type,
            "detail": detail,
            "value_m": f"{value_m:.3f}" if isinstance(value_m, (int, float)) else str(value_m),
            "ego_x": f"{x:.2f}",
            "ego_y": f"{y:.2f}",
            "speed_kmh": f"{speed_kmh:.2f}",
        }
        with open(self.events_csv, "a", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=EVENT_FIELDS).writerow(row)

    def _read_sumo_cars(self):
        try:
            with open(self.priority_snapshot_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("vehicles"), list):
                return data["vehicles"]
        except (OSError, ValueError, TypeError):
            pass
        return []

    @staticmethod
    def _to_body_frame(ego_x, ego_y, ego_yaw, other_x, other_y):
        dx = other_x - ego_x
        dy = other_y - ego_y
        cos_y = math.cos(ego_yaw)
        sin_y = math.sin(ego_yaw)
        fwd = dx * cos_y + dy * sin_y
        lat = -dx * sin_y + dy * cos_y
        return fwd, lat

    def _compute_stop_line_error(self, x, y, approach):
        """Előjeles megállási hiba [m]: >0 a vonal előtt, <0 túlfutás a vonalon."""
        cx, cy = self.stop_junction_pos
        incoming = {
            "N": (0.0, -1.0),
            "S": (0.0, 1.0),
            "E": (-1.0, 0.0),
            "W": (1.0, 0.0),
        }.get(approach)
        if incoming is None:
            return None
        outward_x, outward_y = -incoming[0], -incoming[1]
        dist_along = (x - cx) * outward_x + (y - cy) * outward_y
        return dist_along - self.stop_center_offset_m

    def step(
        self,
        sim_time,
        dt,
        x,
        y,
        yaw,
        speed_kmh,
        target_speed,
        priority_info,
        priority_control,
        light_approach,
        light_status,
        light_crossing_authorized,
        left_turn_phase,
        right_turn_phase,
        lane_change_plan,
        lane_safety,
        lidar_brake_applied,
        obstacle_dist,
    ):
        """Egy vezérlési ciklus eseményeinek és metrikáinak naplózása.

        Visszatérési érték: True, ha elérte a `max_sim_time_s` mérési időkorlátot.
        """
        if math.isnan(speed_kmh):
            speed_kmh = 0.0
        self.sim_time_s = float(sim_time)

        # Megtett út
        if self._last_xy is not None:
            step_d = math.hypot(x - self._last_xy[0], y - self._last_xy[1])
            if step_d < 5.0:  # teleport/reset kizárása
                self.distance_traveled_m += step_d
        self._last_xy = (x, y)

        cars = self._read_sumo_cars()

        # ----------------------------------------------------------
        # 1. Ütközés SUMO-járművel (karosszéria-átfedés vizsgálat)
        # ----------------------------------------------------------
        if self.sim_time_s - self._last_veh_collision_t > 5.0:
            for car in cars:
                try:
                    vid = str(car.get("id", ""))
                    if vid.startswith("webotsVehicle"):
                        continue
                    cx, cy = float(car["x"]), float(car["y"])
                    fwd, lat = self._to_body_frame(x, y, yaw, cx, cy)
                    if abs(fwd) < 4.1 and abs(lat) < 1.75:
                        self.collisions_vehicle += 1
                        self._last_veh_collision_t = self.sim_time_s
                        self._log_event(
                            "COLLISION_VEHICLE",
                            f"SUMO auto={vid}, fwd={fwd:.2f}m, lat={lat:.2f}m",
                            x, y, speed_kmh, math.hypot(fwd, lat),
                        )
                        print(f"[EVAL] UTKOZES SUMO autoval: {vid} (t={self.sim_time_s:.1f}s)", flush=True)
                        break
                except (KeyError, TypeError, ValueError):
                    continue

        # ----------------------------------------------------------
        # 2. Statikus ütközés / elakadás (lámpaoszlop, szalagkorlát)
        # ----------------------------------------------------------
        wants_to_move = (
            target_speed >= 5.0
            and not priority_info.get("hold_brake", False)
            and not lidar_brake_applied
        )
        if wants_to_move and abs(speed_kmh) < 0.5:
            self._stuck_seconds += dt
            if self._stuck_seconds >= 4.0 and (self.sim_time_s - self._last_stuck_event_t > 12.0):
                self.collisions_static_stuck += 1
                self._last_stuck_event_t = self.sim_time_s
                self._log_event(
                    "COLLISION_STATIC_STUCK",
                    f"target={target_speed:.1f} km/h mellett 4s+ allas",
                    x, y, speed_kmh, self._stuck_seconds,
                )
                print(f"[EVAL] STATIKUS ELAKADAS / UTKOZES (t={self.sim_time_s:.1f}s)", flush=True)
        else:
            self._stuck_seconds = 0.0

        # ----------------------------------------------------------
        # 3. STOP-vonal megállási hiba mérése
        # ----------------------------------------------------------
        p_state = priority_info.get("state", "IDLE")
        if p_state == "STOP_WAIT" and self._prev_priority_state != "STOP_WAIT":
            err = self._compute_stop_line_error(x, y, getattr(priority_control, "approach", None))
            if err is not None:
                self.stop_errors_m.append(err)
                if err < -0.35:
                    self.stop_overshoots += 1
                self._log_event(
                    "STOP_LINE_STOP",
                    f"approach={getattr(priority_control, 'approach', '?')}",
                    x, y, speed_kmh, err,
                )
                print(f"[EVAL] STOP-vonal megallas: hiba={err:+.2f} m", flush=True)
        self._prev_priority_state = p_state

        # ----------------------------------------------------------
        # 4. Jelzőlámpás megállás és piros áthajtás
        # ----------------------------------------------------------
        if light_approach is None:
            self._light_approach_active = False
            self._light_stop_logged = False
            self._light_violation_logged = False
        else:
            self._light_approach_active = True
            _, dist_to_line = light_approach
            if light_status in ("RED", "YELLOW", "RED_YELLOW") and not light_crossing_authorized:
                if not self._light_stop_logged and abs(speed_kmh) <= 0.65 and -1.5 <= dist_to_line <= 6.0:
                    self.red_light_stops += 1
                    self._light_stop_logged = True
                    self._log_event("RED_LIGHT_STOP", f"status={light_status}", x, y, speed_kmh, dist_to_line)
                if not self._light_violation_logged and light_status == "RED" and dist_to_line < -2.2 and speed_kmh > 3.0:
                    self.red_light_violations += 1
                    self._light_violation_logged = True
                    self._log_event("RED_LIGHT_VIOLATION", "piros athajtas", x, y, speed_kmh, dist_to_line)
                    print(f"[EVAL] PIROS ATHAJTAS! dist={dist_to_line:.2f}m (t={self.sim_time_s:.1f}s)", flush=True)

        # ----------------------------------------------------------
        # 5. Balra és jobbra kanyarodás eredménye
        # ----------------------------------------------------------
        if self._prev_left_phase == "EXIT" and left_turn_phase is None:
            self.left_turns_ok += 1
            self._log_event("LEFT_TURN_OK", "sikeres balra kanyar", x, y, speed_kmh)
        elif left_turn_phase == "BLOCKED" and self._prev_left_phase != "BLOCKED":
            self.left_turns_blocked += 1
            self._log_event("LEFT_TURN_BLOCKED", f"prev={self._prev_left_phase}", x, y, speed_kmh)
        self._prev_left_phase = left_turn_phase

        if self._prev_right_phase == "EXIT" and right_turn_phase is None:
            self.right_turns_ok += 1
            self._log_event("RIGHT_TURN_OK", "sikeres jobbra kanyar", x, y, speed_kmh)
        elif right_turn_phase == "BLOCKED" and self._prev_right_phase != "BLOCKED":
            self.right_turns_blocked += 1
            self._log_event("RIGHT_TURN_BLOCKED", f"prev={self._prev_right_phase}", x, y, speed_kmh)
        self._prev_right_phase = right_turn_phase

        # ----------------------------------------------------------
        # 6. Kétirányú sávváltások követése
        # ----------------------------------------------------------
        lc_state = lane_change_plan["state"] if lane_change_plan else "IDLE"
        lc_reason = lane_change_plan.get("reason", "") if lane_change_plan else ""
        if getattr(lane_safety, "direction", None) in ("LEFT", "RIGHT"):
            self._active_lc_dir = lane_safety.direction
        if lc_state == "ABORT" and self._prev_lc_state != "ABORT":
            self._lc_saw_abort = True
            self.lane_changes_aborted += 1
            self._log_event("LANE_CHANGE_ABORT", f"dir={self._active_lc_dir}", x, y, speed_kmh)
        elif lc_state == "DONE" and self._prev_lc_state != "DONE":
            if self._active_lc_dir == "LEFT":
                self.lane_changes_left_done += 1
            else:
                self.lane_changes_right_done += 1
            self._log_event("LANE_CHANGE_DONE", f"dir={self._active_lc_dir}", x, y, speed_kmh)
            self._lc_saw_abort = False
        elif lc_state == "CANCELLED" and self._prev_lc_state != "CANCELLED":
            if not self._lc_saw_abort:
                self.lane_changes_cancelled += 1
                self._log_event("LANE_CHANGE_CANCELLED", f"dir={self._active_lc_dir}, {lc_reason}", x, y, speed_kmh)
            self._lc_saw_abort = False
        self._prev_lc_state = lc_state

        # ----------------------------------------------------------
        # 7. LiDAR teljes fékezés: VALÓS autó vs. TÉVES (korlát/tábla)
        # ----------------------------------------------------------
        if lidar_brake_applied and not self._prev_lidar_brake:
            if self.sim_time_s - self._last_lidar_event_t >= 2.0:
                self._last_lidar_event_t = self.sim_time_s
                real_car_ahead = None
                for car in cars:
                    try:
                        vid = str(car.get("id", ""))
                        if vid.startswith("webotsVehicle"):
                            continue
                        fwd, lat = self._to_body_frame(x, y, yaw, float(car["x"]), float(car["y"]))
                        if 0.0 < fwd < (self.lidar_stop_m + 4.5) and abs(lat) < 2.8:
                            real_car_ahead = (vid, fwd, lat)
                            break
                    except (KeyError, TypeError, ValueError):
                        continue
                if real_car_ahead is not None:
                    self.lidar_stops_real += 1
                    vid, fwd, lat = real_car_ahead
                    self._log_event(
                        "LIDAR_STOP_REAL",
                        f"valos SUMO auto={vid} (fwd={fwd:.1f}m, lat={lat:.1f}m)",
                        x, y, speed_kmh, obstacle_dist,
                    )
                else:
                    self.lidar_stops_false += 1
                    self._log_event(
                        "LIDAR_STOP_FALSE",
                        "nincs SUMO auto a folyosoban (korlat/tabla gyanu)",
                        x, y, speed_kmh, obstacle_dist,
                    )
                    print(
                        f"[EVAL] TEVES LIDAR FEKEZES (d={obstacle_dist:.2f}m, kuszob={self.lidar_stop_m:.1f}m, "
                        f"t={self.sim_time_s:.1f}s)",
                        flush=True,
                    )
        self._prev_lidar_brake = bool(lidar_brake_applied)

        # Időkorlát elérése -> automatikus mentés
        if self.max_sim_time_s > 0 and self.sim_time_s >= self.max_sim_time_s:
            if not self._time_limit_notified:
                self._time_limit_notified = True
                self.finalize()
                print(
                    f"\n========== [EVAL] FUTAS KESZ ({self.sim_time_s:.1f} s) ==========\n"
                    f"Eredmeny elmentve: {self.summary_csv}\n"
                    f"Allitsd le a Webots-ot, noveld a TEST_SEED erteket, es inditsd a kovetkezot!\n",
                    flush=True,
                )
            return True
        return False

    def finalize(self):
        """Egyszeri összesítő sor kiírása az `eval_summary.csv` fájlba."""
        if self._saved_final or self.sim_time_s < 5.0:
            return
        self._saved_final = True

        collisions_total = self.collisions_vehicle + self.collisions_static_stuck
        run_success = 1 if (collisions_total == 0 and self.red_light_violations == 0) else 0

        if self.stop_errors_m:
            stop_mean = sum(self.stop_errors_m) / len(self.stop_errors_m)
            abs_errs = [abs(e) for e in self.stop_errors_m]
            stop_abs_mean = sum(abs_errs) / len(abs_errs)
            stop_abs_max = max(abs_errs)
        else:
            stop_mean = stop_abs_mean = stop_abs_max = ""

        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_id": self.run_id,
            "scenario": self.scenario,
            "seed": self.seed,
            "lidar_stop_m": f"{self.lidar_stop_m:.1f}",
            "sim_duration_s": f"{self.sim_time_s:.1f}",
            "distance_traveled_m": f"{self.distance_traveled_m:.1f}",
            "run_success": run_success,
            "collisions_total": collisions_total,
            "collisions_vehicle": self.collisions_vehicle,
            "collisions_static_stuck": self.collisions_static_stuck,
            "stop_events": len(self.stop_errors_m),
            "stop_error_mean_m": f"{stop_mean:.3f}" if stop_mean != "" else "",
            "stop_error_abs_mean_m": f"{stop_abs_mean:.3f}" if stop_abs_mean != "" else "",
            "stop_error_max_abs_m": f"{stop_abs_max:.3f}" if stop_abs_max != "" else "",
            "stop_overshoots": self.stop_overshoots,
            "red_light_stops": self.red_light_stops,
            "red_light_violations": self.red_light_violations,
            "left_turns_total": self.left_turns_ok + self.left_turns_blocked,
            "left_turns_ok": self.left_turns_ok,
            "left_turns_blocked": self.left_turns_blocked,
            "right_turns_total": self.right_turns_ok + self.right_turns_blocked,
            "right_turns_ok": self.right_turns_ok,
            "right_turns_blocked": self.right_turns_blocked,
            "lane_changes_done": self.lane_changes_left_done + self.lane_changes_right_done,
            "lane_changes_left_done": self.lane_changes_left_done,
            "lane_changes_right_done": self.lane_changes_right_done,
            "lane_changes_aborted": self.lane_changes_aborted,
            "lane_changes_cancelled": self.lane_changes_cancelled,
            "lidar_stops_real": self.lidar_stops_real,
            "lidar_stops_false": self.lidar_stops_false,
        }
        with open(self.summary_csv, "a", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=SUMMARY_FIELDS).writerow(row)
        print(
            f"[EVAL] Osszesito mentve: siker={run_success}, utkozes={collisions_total}, "
            f"STOP={len(self.stop_errors_m)}, savvaltas_ok={row['lane_changes_done']}, "
            f"LiDAR valos/teves={self.lidar_stops_real}/{self.lidar_stops_false}",
            flush=True,
        )
