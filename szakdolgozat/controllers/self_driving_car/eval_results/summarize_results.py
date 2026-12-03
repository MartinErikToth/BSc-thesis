"""A `eval_results/eval_summary.csv` és `eval_events.csv` összegző szkriptje.

Futtatás:
    python summarize_results.py

Kiszámítja a szakdolgozat 6.3. táblázatának minden egyes sorát (külön a 3 m-es
és a 8 m-es LiDAR-küszöbű futásokra is), és kiírja a kész szöveget.
"""

import csv
import os
import statistics


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pct(num, den):
    return f"{(100.0 * num / den):.1f}%" if den > 0 else "n/a"


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    summary_path = os.path.join(base_dir, "eval_results", "eval_summary.csv")
    events_path = os.path.join(base_dir, "eval_results", "eval_events.csv")

    rows = load_csv(summary_path)
    events = load_csv(events_path)

    if not rows:
        print("Nincs még mérési adat itt:", summary_path)
        return

    # Szétválogatás LiDAR küszöb szerint (3 m = végleges rendszer, 8 m = előtte)
    rows_3m = [r for r in rows if abs(float(r["lidar_stop_m"]) - 3.0) < 0.5]
    rows_8m = [r for r in rows if abs(float(r["lidar_stop_m"]) - 8.0) < 0.5]

    print(f"Összes rögzített futás: {len(rows)} (3 m: {len(rows_3m)} db, 8 m: {len(rows_8m)} db)\n")

    if rows_3m:
        n3 = len(rows_3m)
        ok_runs = sum(int(r["run_success"]) for r in rows_3m)
        coll_runs = sum(1 for r in rows_3m if int(r["collisions_total"]) > 0)
        total_coll = sum(int(r["collisions_total"]) for r in rows_3m)

        # STOP-vonal esemény szintű pontos statisztika
        stop_vals = [
            float(e["value_m"])
            for e in events
            if e["event_type"] == "STOP_LINE_STOP" and abs(float(e["lidar_stop_m"]) - 3.0) < 0.5
        ]
        stop_abs = [abs(v) for v in stop_vals]

        rl_stops = sum(int(r["red_light_stops"]) for r in rows_3m)
        rl_viol = sum(int(r["red_light_violations"]) for r in rows_3m)

        lt_ok = sum(int(r["left_turns_ok"]) for r in rows_3m)
        lt_blk = sum(int(r["left_turns_blocked"]) for r in rows_3m)
        lt_tot = lt_ok + lt_blk

        rt_ok = sum(int(r["right_turns_ok"]) for r in rows_3m)
        rt_blk = sum(int(r["right_turns_blocked"]) for r in rows_3m)

        lc_done = sum(int(r["lane_changes_done"]) for r in rows_3m)
        lc_left = sum(int(r["lane_changes_left_done"]) for r in rows_3m)
        lc_right = sum(int(r["lane_changes_right_done"]) for r in rows_3m)
        lc_abort = sum(int(r["lane_changes_aborted"]) for r in rows_3m)
        lc_canc = sum(int(r["lane_changes_cancelled"]) for r in rows_3m)
        lc_tot = lc_done + lc_abort + lc_canc

        lidar3_false = [int(r["lidar_stops_false"]) for r in rows_3m]
        lidar3_real = [int(r["lidar_stops_real"]) for r in rows_3m]

        print("=== KÉSZ ADATOK A 6.3. TÁBLÁZATHOZ (3,0 m végleges rendszer) ===")
        print(f"1. Teljes pályakör (N={n3}): {ok_runs}/{n3} sikeres ({pct(ok_runs, n3)}), "
              f"{coll_runs} ütközéses futás (összesen {total_coll} esemény)")
        if stop_vals:
            sd = statistics.stdev(stop_abs) if len(stop_abs) > 1 else 0.0
            print(f"2. STOP-vonal pontosság ({len(stop_vals)} megállás): "
                  f"átlagos abs. hiba = {statistics.mean(stop_abs):.2f} ± {sd:.2f} m, "
                  f"előjeles átlag = {statistics.mean(stop_vals):+.2f} m, "
                  f"max = {max(stop_abs):.2f} m")
        else:
            print("2. STOP-vonal pontosság: még nincs rögzített STOP-esemény")
        print(f"3. Jelzőlámpa: {rl_stops} szabályos megállás, {rl_viol} piros áthajtás "
              f"({pct(rl_stops, rl_stops + rl_viol)} szabályos)")
        print(f"4. Balra kanyarodás: {lt_ok}/{lt_tot} sikeres ({pct(lt_ok, lt_tot)}), "
              f"{lt_blk} blokkolt  |  (Jobbra: {rt_ok}/{rt_ok + rt_blk} sikeres)")
        print(f"5. Kétirányú sávváltás ({lc_tot} kísérlet): {lc_done} sikeres ({pct(lc_done, lc_tot)}; "
              f"balra {lc_left}, jobbra {lc_right}), {lc_abort} megszakított (ABORT), {lc_canc} elhalasztott")
        print(f"7. LiDAR (3,0 m küszöb, N={n3}): átlagosan {statistics.mean(lidar3_false):.2f} téves fékezés/futás "
              f"(összesen {sum(lidar3_false)} téves, {sum(lidar3_real)} valós jármű előtti megállás)")

    if rows_8m:
        n8 = len(rows_8m)
        lidar8_false = [int(r["lidar_stops_false"]) for r in rows_8m]
        lidar8_real = [int(r["lidar_stops_real"]) for r in rows_8m]
        print(f"\n=== ÖSSZEHASONLÍTÁS: 8,0 m LiDAR küszöb (ELŐTTE, N={n8}) ===")
        print(f"6. LiDAR (8,0 m küszöb, N={n8}): átlagosan {statistics.mean(lidar8_false):.2f} téves fékezés/futás "
              f"(összesen {sum(lidar8_false)} téves, {sum(lidar8_real)} valós megállás)")
        if rows_3m and sum(lidar8_false) > 0:
            mean8 = statistics.mean(lidar8_false)
            mean3 = statistics.mean(lidar3_false)
            reduction = (1.0 - mean3 / mean8) * 100.0
            print(f"   -> Téves LiDAR-fékezések csökkenése 8 m -> 3 m között: {reduction:.1f}%")


if __name__ == "__main__":
    main()
