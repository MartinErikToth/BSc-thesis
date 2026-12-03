"""A kereszteződés jelzőlámpáinak vezérlése és állapotának megosztása."""

import json
from pathlib import Path
from controller import Robot

GREEN_DURATION = 42.0
YELLOW_DURATION = 3.0
CYCLE_DURATION = 2 * (GREEN_DURATION + YELLOW_DURATION)
STATE_FILE = Path(__file__).resolve().parent / "traffic_light_state.json"

# Egy lámpacsoporthoz három-három LED tartozik.
GROUP_A = (0, 1, 2, 6, 7, 8)
GROUP_B = (3, 4, 5, 9, 10, 11)


def current_phases(sim_time):
    """Visszaadja a két forgalmi irány pillanatnyi jelzését."""
    elapsed = sim_time % CYCLE_DURATION
    if elapsed < GREEN_DURATION:
        return "GREEN", "RED"
    if elapsed < GREEN_DURATION + YELLOW_DURATION:
        return "YELLOW", "RED"
    if elapsed < GREEN_DURATION + 2 * YELLOW_DURATION:
        return "RED", "RED_YELLOW"
    if elapsed < 2 * GREEN_DURATION + YELLOW_DURATION:
        return "RED", "GREEN"
    return "RED", "YELLOW"


def update_lights(lights, indices, phase):
    """Beállítja a megadott lámpacsoport piros, sárga és zöld LED-jeit."""
    red_on = phase in ("RED", "RED_YELLOW")
    yellow_on = phase in ("YELLOW", "RED_YELLOW")
    green_on = phase == "GREEN"
    for i in indices:
        for device, active in zip(lights[i], (red_on, yellow_on, green_on)):
            if device is not None:
                device.set(1 if active else 0)


def write_phases(sim_time, phases):
    """Atomikusan menti az állapotot a jármű és a feliratvezérlő számára."""
    data = {
        "sim_time": sim_time,
        "lane_a": phases[0],
        "lane_b": phases[1],
    }
    temporary = STATE_FILE.with_name(STATE_FILE.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(STATE_FILE)


def main():
    robot = Robot()
    time_step = int(robot.getBasicTimeStep())
    lights = [
        (
            robot.getDevice(f"red light {i}"),
            robot.getDevice(f"orange light {i}"),
            robot.getDevice(f"green light {i}"),
        )
        for i in range(12)
    ]

    last_phases = None
    last_written = -float("inf")
    last_error = -float("inf")

    while robot.step(time_step) != -1:
        now = robot.getTime()
        phases = current_phases(now)
        update_lights(lights, GROUP_A, phases[0])
        update_lights(lights, GROUP_B, phases[1])

        # Fázisváltáskor azonnal, egyébként fél másodpercenként frissítünk.
        if phases != last_phases or now - last_written >= 0.5:
            try:
                write_phases(now, phases)
                last_phases = phases
                last_written = now
            except OSError as exc:
                # A fájlírás hibája nem szakíthatja meg a fizikai lámpák vezérlését.
                if now - last_error >= 3.0:
                    print("[LÁMPA] Nem sikerült menteni a lámpafázist:", exc)
                    last_error = now


if __name__ == "__main__":
    main()
