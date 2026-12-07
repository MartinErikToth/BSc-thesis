"""A jelzőlámpák fölötti szövegtáblák frissítése a Webots világában.

A fizikai lámpák működése a traffic_light_supervisor feladata. Ez a
külön Supervisor kizárólag a négy szövegtábla megjelenését módosítja.
"""

import json
from pathlib import Path
from controller import Supervisor

STATE_FILE = (Path(__file__).resolve().parent.parent /
              "traffic_light_supervisor" / "traffic_light_state.json")

IMAGE_NAMES = {
    "RED": "red",
    "GREEN": "green",
    "YELLOW": "yellow",
    "RED_YELLOW": "red_yellow",
}


def read_signal_state(simulation_time):
    """A régi vagy érvénytelen fájladat nem módosíthatja a feliratot."""
    try:
        with STATE_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        age = simulation_time - float(data["sim_time"])
        if not -0.5 <= age <= 2.0:
            return None
        lane_a, lane_b = data["lane_a"], data["lane_b"]
        if lane_a not in IMAGE_NAMES or lane_b not in IMAGE_NAMES:
            return None
        return lane_a, lane_b
    except (OSError, ValueError, TypeError, KeyError):
        return None


def find_label_textures(supervisor):
    fields = {}
    for index in range(4):
        name = f"TRAFFIC_LIGHT_LABEL_SHAPE_{index}"
        node = supervisor.getFromDef(name)
        if node is None:
            print(f"[LAMPA FELIRAT] Hianyzik a 3D objektum: {name}", flush=True)
            continue
        try:
            appearance = node.getField("appearance").getSFNode()
            texture = appearance.getField("baseColorMap").getSFNode()
            fields[index] = texture.getField("url")
        except (AttributeError, TypeError) as error:
            print(f"[LAMPA FELIRAT] Nem erheto el a textura: {error}", flush=True)
    return fields


def main():
    supervisor = Supervisor()
    time_step = max(1, int(supervisor.getBasicTimeStep()))
    fields = find_label_textures(supervisor)
    print(f"[LAMPA FELIRAT] Aktiv 3D feliratok: {len(fields)}/4", flush=True)
    if len(fields) != 4:
        print("[LAMPA FELIRAT] Ellenorizd a city.wbt fajlt.", flush=True)

    displayed = {}
    last_warning = -10.0
    while supervisor.step(time_step) != -1:
        now = supervisor.getTime()
        phases = read_signal_state(now)
        if phases is None:
            states = ("unknown",) * 4
            if now - last_warning >= 10.0:
                print("[LAMPA FELIRAT] Nincs friss lampafazis-adat.", flush=True)
                last_warning = now
        else:
            lane_a, lane_b = phases
            # Az első és a harmadik oszlop A, a második és a negyedik B.
            states = (IMAGE_NAMES[lane_a], IMAGE_NAMES[lane_b],
                      IMAGE_NAMES[lane_a], IMAGE_NAMES[lane_b])
        for index, field in fields.items():
            color = states[index]
            if displayed.get(index) == color:
                continue
            try:
                field.setMFString(0, f"textures/traffic_light_{color}.png")
                displayed[index] = color
                print(f"[LAMPA FELIRAT] {index + 1}. oszlop: {color.upper()}", flush=True)
            except (AttributeError, TypeError) as error:
                print(f"[LAMPA FELIRAT] Nem sikerult frissiteni: {error}", flush=True)


if __name__ == "__main__":
    main()
