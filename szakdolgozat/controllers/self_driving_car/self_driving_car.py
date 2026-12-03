"""self_driving_car controller - Fő vezérlő modul az önvezető autóhoz."""

import math
import os
import time
import re
import random
import unicodedata
from vehicle import Driver
import numpy as np
import cv2
from ultralytics import YOLO

# SUMO-hálózati sávgeometria és opcionális mérési naplózó
from road_navigation import RoadLaneMap, default_network_path
# from eval_logger import SimulationEvaluator
#
# Mérési beállítások (reprodukáláshoz engedélyezhető)
# TEST_SEED = 1
# TEST_SCENARIO = "lidar_3m"
# TEST_MAX_SIM_S = 120.0
# random.seed(TEST_SEED)

# A szimulációs világ aktuális időlépése (time step)
TIME_STEP = 50

# Globális memóriaváltozók és állapotjelzők
seen_signs = set() 
UNKNOWN = 99999.99
yolo_cooldowns = {}
sign_votes = {}
yolo_model_toggle = True # Váltókapcsoló a két YOLO modell közötti futtatáshoz

# Sebesség- és eseménykezelő időzítők
active_speed_limit = 50.0 
strong_curve_timer = 0

# Kereszteződés- és megálláskezelő állapotváltozók
intersection_timer = 0     
preparing_to_stop = 0

# Vonal-követő (Line following) PID szabályozó konstansai
KP = 0.25 # Proporcionális tag (jelenlegi hiba)
KI = 0.006 # Integráló tag (múltbeli hibák összege)
KD = 1.582 # Deriváló tag (hiba változásának sebessége)
PID_need_reset = False

current_lane = "UNKNOWN"
planned_decision = None
lane_change_command = None


# Kereszteződések adatbázisa (középpontok koordinátái és típusai)
INTERSECTIONS = [
    {"pos": (45.1, -44.9), "type": "light", "id": "Main_Light"},
    {"pos": (-45.0, 45.0), "type": "sign", "id": "Second_Normal"}
]

# A sárga vonal szögét szűrő mozgóátlag ablakának mérete
FILTER_SIZE = 3

# filter_angle függvény globális változói
first_call = True
old_value = []

# Lidar (lézerszkenner) távolságmérő adata
obstacle_dist = 0.0

# Kormányzási szög
steering_angle = 0.0

# YOLO (objektumfelismerő) modellek betöltése
print("YOLO modellek betöltése...")
yolo_general = YOLO('yolov8n.pt') # Általános objektumokhoz
yolo_model = YOLO('best.pt')
print("YOLO modellek sikeresen betöltve!")

def print_help():
    """Kiírja a konzolra a manuális vezetéshez szükséges billentyűkombinációkat."""
    print("You can drive this car!\n")
    print("Select the 3D window and then use the cursor keys to:\n")
    print("[LEFT]/[RIGHT] - steer\n")
    print("[UP]/[DOWN] - accelerate/slow down\n")


# ==========================================
# VEZETÉSI FUNKCIÓK (DRIVING)
# ==========================================

def set_autodrive(autodrive, has_camera, onoff):
    """Be- vagy kikapcsolja az önvezető módot, ellenőrizve a kamera meglétét."""
    if autodrive == onoff:
        pass
    autodrive = onoff
    match autodrive:
        case False:
            print("switching to manual drive...\n")
            print("hit [A] to return to auto-drive.\n")
            pass
        case True:
            if has_camera:
                print("switching to auto-drive...\n")
            else:
                print("impossible to switch auto-drive on without camera...\n")
            pass                                        

def set_speed(driver, kmh):
    """Beállítja az autó célsebességét, maximum 250 km/h-ra korlátozva."""
    if kmh > 250.0:
        kmh = 250.0
    driver.setCruisingSpeed(kmh)

def set_steering_angle(driver, wheel_angle):  
    """
    Beállítja a kormányszöget. Pozitív érték: jobbra, negatív: balra.
    Biztosítja a fokozatos kormányzást (max 0.1 radián lépésenként) és a maximális kitérést (-0.5 és 0.5 között).
    """
    global steering_angle
    if wheel_angle - steering_angle > 0.1:
        wheel_angle = steering_angle + 0.1
    if wheel_angle - steering_angle < -0.1:
        wheel_angle = steering_angle - 0.1
    steering_angle = wheel_angle
    
    if wheel_angle > 0.5:
        wheel_angle = 0.5
    elif wheel_angle < -0.5:
        wheel_angle = -0.5
    
    driver.setSteeringAngle(wheel_angle)
    return wheel_angle
    
def change_manual_steer_angle(driver, autodrive, has_camera, manual_steering, inc):
    """Manuális kormányzási parancsok végrehajtása és az önvezető mód kikapcsolása."""
    global steering_angle
    set_autodrive(autodrive, has_camera, False)
    new_manual_steering = manual_steering + inc
    if new_manual_steering <= 25.0 and new_manual_steering >= -25.0:
        manual_steering = new_manual_steering
        set_steering_angle(driver, manual_steering * 0.02)

    if manual_steering == 0:
        print("going straight\n")
    else:
        print("turning: ", steering_angle, "left" if steering_angle < 0 else "right")
        
def check_keyboard(driver, keyboard, autodrive, has_camera, manual_steering):
    """Lekérdezi a billentyűzetet és végrehajtja a megfelelő sebesség- vagy iránymódosítást."""
    global steering_angle
    key = keyboard.getKey() - keyboard.CONTROL
    speed = driver.getCurrentSpeed()
    match key: 
        case keyboard.UP:
            set_speed(driver, speed + 5.0) 
            pass
        case keyboard.DOWN:
            set_speed(driver, speed - 5.0)
            pass
        case keyboard.RIGHT:
            change_manual_steer_angle(driver, autodrive, has_camera, manual_steering, +1)
            pass
        case keyboard.LEFT:
            change_manual_steer_angle(driver, autodrive, has_camera, manual_steering, -1)
            pass
        case 'A':
            set_autodrive(autodrive, has_camera, True)
            pass

# ==========================================
# KÉPFELDOLGOZÁS (IMAGE PROCESSING)
# ==========================================

def color_diff(pixel, ref):
    """Kiszámítja a különbséget egy adott pixel és egy referencia szín (RGB) között."""
    diff = 0
    for i in range(3):
        d = int(pixel[i]) - int(ref[i])
        diff += abs(d)
    return diff
    
def process_camera_image(camera_width, camera_height, camera_fov, camera_image, lane_change=None):
    """
    Feldolgozza az elülső kamera képét a sávtartáshoz.
    Megkeresi a sárga (belső), fehér (osztó) és padka (külső) vonalakat,
    majd kiszámítja a sáv közepét és a kormányszöget.
    """
    global current_lane 
    
    # Referencia színek a sávfelismeréshez
    REF_YELLOW = [95, 187, 203] 
    REF_WHITE = [255, 255, 255] 
    
    sumx_yellow = 0
    count_yellow = 0
    sumx_white = 0
    count_white = 0
    sumx_edge = 0
    count_edge = 0
    
    # A kép alsó 30%-át vizsgáljuk (az úttest)
    start_y = int(camera_height * 0.70) 
    end_y = int(camera_height * 1.0)
    
    # Középső holttér, ahol nem keresünk vonalat
    ignore_left = int(camera_width * 0.40)
    ignore_right = int(camera_width * 0.60)
    
    for y in range(start_y, end_y):
        edge_found_in_row = False 
        for x in range(camera_width):
            pixel_x = x
            if ignore_left < pixel_x < ignore_right:
                continue

            index = (y * camera_width + x) * 4
            r = camera_image[0 + index]
            g = camera_image[1 + index]
            b = camera_image[2 + index]
            pixel = [r, g, b]
            
            # Sárga vonal szigorúan csak bal oldalon
            if color_diff(pixel, REF_YELLOW) < 30:
                sumx_yellow += pixel_x
                count_yellow += 1
            # Fehér vonal bárhol
            elif color_diff(pixel, REF_WHITE) < 60:
                sumx_white += pixel_x
                count_white += 1
            # Padka szigorúan csak jobb oldalon
            elif pixel_x >= ignore_right and r > 100 and g > 90 and b < 180:
                if not edge_found_in_row:
                    sumx_edge += pixel_x
                    count_edge += 1
                    edge_found_in_row = True

    # Zajszűrés: túl kevés pixel esetén nullázzuk a számlálót
    if count_yellow < 10: count_yellow = 0
    if count_white < 10: count_white = 0
    if count_edge < 5: count_edge = 0 

    # Súlypontok (X koordináták) kiszámítása
    pos_yellow = float(sumx_yellow) / count_yellow if count_yellow > 0 else -1
    pos_white = float(sumx_white) / count_white if count_white > 0 else -1
    pos_edge = float(sumx_edge) / count_edge if count_edge > 0 else -1
    # ========================================================
    # 1. ÁLLAPOT (MEMÓRIA) FRISSÍTÉSE (Sáv meghatározása)
    # ========================================================
    if count_white > 0:
        # Ha látjuk a fehér osztóvonalat, a helyzete egyértelműen meghatározza a sávot:
        if pos_white > (camera_width / 2.0):
            current_lane = "INNER"  # A fehér vonal a kép jobb felén van
        else:
            current_lane = "OUTER"  # A fehér vonal a kép bal felén van
    elif count_yellow > 0:
        current_lane = "INNER"      # Csak sárgát látunk (pl. nagyon balra húztunk)
    elif count_edge > 0:
        current_lane = "OUTER"      # Csak padkát látunk (pl. nagyon jobbra húztunk)

    # ========================================================
    # 2. SÁVVÁLTÓ MANŐVER (Lágyított átvezetés)
    # ========================================================
    if lane_change == "RIGHT":
        if current_lane != "OUTER":
            # Finoman eltolt célpont a fehér vonaltól jobbra
            if count_white > 0:
                target = pos_white + (camera_width * 0.25)
            else:
                target = camera_width * 0.60 
            return (target / camera_width - 0.5) * camera_fov
            
    elif lane_change == "LEFT":
        if current_lane != "INNER":
            # Finom átsorolás balra
            if count_white > 0:
                target = pos_white - (camera_width * 0.25)
            else:
                target = camera_width * 0.40 
            return (target / camera_width - 0.5) * camera_fov

    # ========================================================
    # 3. NORMÁL SÁVTARTÁS (Zárt láncú követés)
    # ========================================================
    if current_lane == "INNER":
        # Sávközép keresése a belső sávban
        if count_yellow > 0 and count_white > 0:
            lane_center = (pos_yellow + pos_white) / 2.0
        elif count_yellow > 0:
            lane_center = pos_yellow + (camera_width * 0.25)
        elif count_white > 0:
            lane_center = pos_white - (camera_width * 0.25)
        else:
            return UNKNOWN
        return (lane_center / camera_width - 0.5) * camera_fov
        
    elif current_lane == "OUTER":
        # Sávközép keresése a külső sávban
        if count_white > 0 and count_edge > 0:
            lane_center = (pos_white + pos_edge) / 2.0
        elif count_edge > 0:
            lane_center = pos_edge - (camera_width * 0.25)
        elif count_white > 0:
            lane_center = pos_white + (camera_width * 0.25)
        else:
            return UNKNOWN
        return (lane_center / camera_width - 0.5) * camera_fov

    return UNKNOWN

def filter_angle(new_value):
    """Kisimítja a sávközép kormányszögét egy mozgóátlag szűrő (FILTER_SIZE) segítségével."""
    global first_call
    global old_value 

    if first_call or new_value == UNKNOWN:
        old_value = [0.0] * FILTER_SIZE
        first_call = False
    else: 
        for i in range(FILTER_SIZE - 1):
            old_value[i] = old_value[i + 1]

    if new_value == UNKNOWN:
        return UNKNOWN
    else:
        old_value[FILTER_SIZE - 1] = new_value
        sum_val = 0.0
        for i in range(FILTER_SIZE):
            sum_val += old_value[i]        
        return float(sum_val) / FILTER_SIZE

# KRESZ-táblák osztályozása és alapértelmezett küszöbök
STOP_LABEL_KEYWORDS = ('stop', 'allj', 'allj elsobbsegadas kotelezo')
YIELD_LABEL_KEYWORDS = ('yield', 'give way', 'elsobbsegadas kotelezo')
SPEED_SIGN_LIMITS = (30, 50, 60)
# A végleges üzemi táblafelismerési küszöb (a 14 szimulációs mérés 0.50-nel futott)
SIGN_CONF_THRESHOLD = 0.40
# True esetén az ismert STOP-os mellékágon GPS-alapú tartalék is aktív
# False esetén kizárólag a felismert táblára lép működésbe a STOP-vezérlés
MAP_STOP_FALLBACK = True


def normalize_sign_label(label):
    normalized = unicodedata.normalize('NFKD', str(label).lower())
    normalized = ''.join(ch for ch in normalized if not unicodedata.combining(ch))
    normalized = re.sub(r'[_\-]+', ' ', normalized)
    return ' '.join(normalized.split())


def classify_sign(label, near_known_stop=False):
    """Eredmény: ('SPEED', km/h), ('STOP'/'YIELD'/'CURVE', None) vagy (None, None)."""
    name = normalize_sign_label(label)
    # A feloldást jelző táblát nem szabad újra korlátozásként értelmezni.
    if any(word in name for word in ('felold', 'vege', 'end of', 'end speed', 'limit end', ' end', 'end ')):
        return None, None
    if 'stop' in name or name == 'allj' or 'allj elsobbsegadas' in name:
        return 'STOP', None
    if 'elsobbsegadas kotelezo' in name:
        return ('STOP' if near_known_stop else 'YIELD'), None
    if any(word in name for word in ('yield', 'give way')):
        return 'YIELD', None
    for speed in SPEED_SIGN_LIMITS:
        if re.search(r'(?<!\d)' + str(speed) + r'(?!\d)', name):
            return 'SPEED', float(speed)
    if any(k in name for k in ('strong left', 'strong right', 'veszelyes bal kanyar', 'veszelyes jobb kanyar')):
        return 'CURVE', None
    return None, None


def process_signs(width, height, image, priority_control=None, ego_pose=None, sim_time=None):
    """
    YOLO neurális hálózattal feldolgozza a kamera képét, detektálja a KRESZ táblákat és objektumokat.
    A felismerés a vezetési szabályok bemenete; a GPS/SUMO a végrehajtáshoz segít.
    """
    global yolo_cooldowns
    global yolo_model_toggle
    global active_speed_limit, strong_curve_timer
    global intersection_timer, preparing_to_stop
    
    if image is None: return
    
    # Adatok előkészítése az OpenCV / YOLO számára
    img_array = np.frombuffer(image, np.uint8).reshape((height, width, 4))
    img_bgr = img_array[:, :, :3].copy() 

    if yolo_model_toggle:
        # Általános objektumok (pl. autók, gyalogosok) detektálása
        target_classes_general = [0, 2, 3, 5, 7, 9]
        results_general = yolo_general(img_bgr, verbose=False, imgsz=640, classes=target_classes_general)
        
        for result in results_general:
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf > 0.50:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    class_id = int(box.cls[0])
                    raw_name = yolo_general.names[class_id] 
                    
                    label = f"{raw_name} {int(conf*100)}%"
                    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(img_bgr, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                    
                    print(f"[OBJEKTUM LÁTÓHATÁRON]: {label}")
    else:
        # KRESZ táblák detektálása a végleges táblafelismerő modellel ('test.pt', 22. epoch)
        results_signs = yolo_model(img_bgr, verbose=False, imgsz=800)
        
        for result in results_signs:
            best_class_0_box = None
            best_class_0_conf = -1.0
            other_boxes = []

            for box in result.boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                
                if conf >= SIGN_CONF_THRESHOLD:
                    if cls_id == 0:
                        if conf > best_class_0_conf:
                            best_class_0_conf = conf
                            best_class_0_box = box
                    else:
                        other_boxes.append(box)
            
            boxes_to_draw = other_boxes
            if best_class_0_box is not None:
                boxes_to_draw.append(best_class_0_box)

            # Detektált táblák feldolgozása és távolságbecslés
            for box in boxes_to_draw:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                raw_class_name = yolo_model.names[int(box.cls[0])]
                conf = float(box.conf[0])

                # Doboz relatív magassága a teljes képhez képest (távolság becslése)
                box_h = y2 - y1
                relative_h = box_h / height
                
                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 0, 255), 3)
                label = f"{raw_class_name} {int(conf*100)}%"
                cv2.putText(img_bgr, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                near_known_stop = False
                if ego_pose is not None:
                    ex, ey, eyaw = ego_pose
                    cx, cy = PRIORITY_JUNCTIONS['Second_Normal']
                    dx, dy = ex-cx, ey-cy
                    approach = _priority_classify(dx, dy)
                    heading = _priority_incoming_direction(approach)
                    near_known_stop = (approach in ('N', 'S') and
                                       math.hypot(dx,dy) < 70.0 and
                                       abs(dx) < 12.0 and
                                       math.cos(eyaw)*heading[0]+math.sin(eyaw)*heading[1] > 0.65)
                sign_kind, limit = classify_sign(raw_class_name, near_known_stop)
 
                if sign_kind == 'SPEED':
                    # A hatályos sebességkorlátozás a következő tábláig érvényben marad
                    if active_speed_limit != limit:
                        active_speed_limit = limit
                        print(f'[SEBESSEG TABLA] Uj korlatozas: {limit:.0f} km/h')
                elif sign_kind in ('STOP', 'YIELD'):
                    if relative_h >= 0.035 and priority_control is not None and ego_pose is not None:
                        if priority_control.observe_sign(sign_kind, *ego_pose, sim_time=sim_time):
                            preparing_to_stop = True
                    print(f'[ELSOBBSEG TABLA] {sign_kind}: {raw_class_name}, meret={relative_h:.3f}')
                elif sign_kind == 'CURVE':
                    # Figyelmeztető tábla: rövid ideig óvatos kanyarsebesség.
                    strong_curve_timer = max(strong_curve_timer, int(5.0 * 1000 / TIME_STEP))

                print(f"[TÁBLA DETEKTÁLVA]: {label}")
                
    # MEGJELENÍTÉS A DISPLAY-EN (YOLO feed kivetítése a jármű belső kijelzőjére)
    display = driver.getDevice('Yolodisplay')
    if display:
        disp_w = display.getWidth()
        disp_h = display.getHeight()
        
        img_to_show = cv2.resize(img_bgr, (disp_w, disp_h))
        img_bgra = cv2.cvtColor(img_to_show, cv2.COLOR_BGR2BGRA)
        img_data = img_bgra.tobytes()
        
        ir = display.imageNew(img_data, display.BGRA, disp_w, disp_h)
        display.imagePaste(ir, 0, 0, False)
        display.imageDelete(ir)

    # Váltás a két modell között a következő futtatásra
    yolo_model_toggle = not yolo_model_toggle
    
    
def calculate_pure_pursuit(current_x, current_y, current_yaw, target_x, target_y):
    """
    Pure Pursuit algoritmus a célpont (waypoint) követéséhez a kereszteződésben.
    Kiszámítja a szükséges kormányszöget és az ajánlott sebességet a távolság és a szögeltérés alapján.
    """
    WHEELBASE = 2.93  # A tengelytáv (méterben)
    
    dx = target_x - current_x
    dy = target_y - current_y
    distance = math.sqrt(dx**2 + dy**2)
    
    # Ha elértük a célpontot (1.5 méteren belül)
    if distance < 1.5:
        return 0.0, 0.0, True  

    target_angle = math.atan2(dy, dx)
    
    alpha = target_angle - current_yaw
    # Szög normalizálása -pi és pi közé
    while alpha > math.pi: alpha -= 2.0 * math.pi
    while alpha < -math.pi: alpha += 2.0 * math.pi
    
    # Pure pursuit kormányszög formula
    steering_angle = -math.atan2(2.0 * WHEELBASE * math.sin(alpha), distance)
    steering_angle = max(-0.5, min(0.5, steering_angle))
    
    # Sebesség csökkentése éles kanyarodáskor
    target_speed = 40.0 * (1.0 - abs(steering_angle) / 0.5)
    target_speed = max(15.0, target_speed)
    
    return steering_angle, target_speed, False
    
    
# ======================================================================
# JELZŐLÁMPÁS CSOMÓPONT ÉS KANYARODÁSI KONSTANSOK
# ======================================================================
LIGHT_CENTER = (45.1, -44.9)
LIGHT_APPROACH_RADIUS_M = 65.0  # Ennel tavolabb nem figyeljuk a lampat
LIGHT_LANE_LATERAL_M = 12.5
LIGHT_STOP_CENTER_OFFSET_M = 14.4  # BMW kozepe / keresztezodes kozepe
LIGHT_BRAKE_DECEL_MSS = 3.5
LIGHT_CHECK_EVERY_N_TICKS = 8      # YOLO 0.4 szimulacios masodpercenkent; a mar felismert szint kozben minden frame-ben olvassuk
LIGHT_CONFIRM_FRAMES = 2          # 1 piros talalat nem eleg
# A szimulált V2I LED-fázis az elsődleges forrás; a kamera piros jelzése tartalék.
LIGHT_PHASE_MAX_AGE_S = 1.25
LIGHT_CAMERA_MAX_AGE_S = 1.1
LIGHT_STOP_LINE_TOLERANCE_M = -1.5
LIGHT_STATE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'traffic_light_supervisor', 'traffic_light_state.json'
)
# Jobbra kanyarodási paraméterek (lámpaoszlop-kikerüléssel, R ≈ 5,5 m)
LIGHT_RIGHT_TURN_ENTRY_M = 12.0
LIGHT_RIGHT_TURN_MIN_POLE_CLEARANCE_M = 1.10
LIGHT_RIGHT_TURN_STEER_RAD = 0.49
LIGHT_RIGHT_TURN_HEADING_DEG = 80.0
LIGHT_RIGHT_TURN_OUT_LANE_M = 7.8
LIGHT_RIGHT_TURN_OUT_FORWARD_M = 32.0
LIGHT_RIGHT_TURN_MAX_KMH = 8.0
LIGHT_RIGHT_TURN_MAP_MAX_ERROR_M = 5.0

# Balra kanyarodási paraméterek (SUMO kimeneti belső sáv követése)
LEFT_TURN_STEER_RAD = -0.39
LEFT_TURN_LANE_RIGHT_BIAS_M = 0.25
LEFT_TURN_INNER_LANE_CENTER_M = 2.70
LEFT_TURN_MAX_KMH = 9.0
LEFT_TURN_HEADING_DEG = 82.0
LEFT_TURN_MAP_MAX_ERROR_M = 8.5
LEFT_TURN_EXIT_STABLE_FRAMES = 12


def get_light_approach(x, y, yaw):
    """Csak a (45,-45) keresztezodest VALOBAN megkozelito BMW-re ervenyes.

    Visszaadja: (kozponttol a bejarat iranyaban mert tavolsag [m],
                  megallasi pontig hatralevo tavolsag [m]); vagy None.
    """
    cx, cy = LIGHT_CENTER
    dx, dy = x - cx, y - cy
    radius = math.hypot(dx, dy)
    if not (7.0 < radius <= LIGHT_APPROACH_RADIUS_M):
        return None
    approach = _priority_classify(dx, dy)
    tx, ty = _priority_incoming_direction(approach)
    lateral = abs(dy) if approach in ('E', 'W') else abs(dx)
    forward_alignment = math.cos(yaw) * tx + math.sin(yaw) * ty
    if lateral > LIGHT_LANE_LATERAL_M or forward_alignment < 0.67:
        return None
    center_distance = dx * -tx + dy * -ty
    return center_distance, center_distance - LIGHT_STOP_CENTER_OFFSET_M



def light_approach_speed_cap(distance_to_line):
    """Megallasi sebesseg (km/h) a lampas stopvonaltol mert tavolsagbol.

    Megkozeliteskor folyamatos lassitas, a stopvonaltol 1.1 m-re STOP.
    A jarmu kozepe es lokharitoja kozt szandekos biztonsagi tartalek van.
    """
    if distance_to_line <= 1.1:
        return 0.0
    remaining = max(0.0, distance_to_line-0.70)
    return min(30.0, 3.6*math.sqrt(2.0*LIGHT_BRAKE_DECEL_MSS*remaining))


def read_real_traffic_light_state(sim_time, x, y, state_path=None):
    """A lampavezerlo tenyleges LED-jelzeset olvassa a sajat iranyunkhoz.

    A lampatestek elhelyezese szerint E/W -> lane_a (0., 2. kar),
    N/S -> lane_b (1., 3. kar). A controller kozel 0.5 masodpercenkent
    publikál. Elavult vagy hianyzo adat nem jelent implicit zoldet.
    """
    path = state_path or LIGHT_STATE_PATH
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            message = json.load(fh)
        if not isinstance(message, dict):
            return None
        age = float(sim_time) - float(message['sim_time'])
        if not (-0.2 <= age <= LIGHT_PHASE_MAX_AGE_S):
            return None
        approach = _priority_classify(x-LIGHT_CENTER[0], y-LIGHT_CENTER[1])
        group = 'lane_a' if approach in ('E', 'W') else 'lane_b'
        state = message.get(group)
        return state if state in ('GREEN', 'RED', 'YELLOW', 'RED_YELLOW') else None
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


def lidar_three_meter_speed_cap(distance_m):
    """LiDAR STOP csak <=3 m; tavolabb folytonos sebessegkorlatozas.

    Fontos: 50 km/h sebessegrol nem lehet csak 3 m-en belul elkezdeni
    fekeztetni. A kornyezo tavolsagban megelozo lassitas szukseges.
    """
    if distance_m <= LIDAR_STOP_THRESHOLD_M:
        return 0.0
    available = max(0.0, distance_m-LIDAR_STOP_THRESHOLD_M)
    safe_kmh = 3.6*math.sqrt(2.0*LIDAR_BRAKE_DECEL_MSS*available)
    return max(4.0, safe_kmh)

def _largest_bright_blob(mask):
    """Egybefuggo fenyfoltot kovetel, nem eleg 1 voros pixel."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count < 2:
        return 0
    return int(stats[1:, cv2.CC_STAT_AREA].max())


def _read_lamp_color(roi):
    """Csak egy lampafej kereten beluli, osszefuggo vilagito folt szamit."""
    if roi is None or roi.size == 0:
        return None, 0
    h, w = roi.shape[:2]
    if h < 7 or w < 4:
        return None, 0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(cv2.inRange(hsv, (0, 105, 145), (11, 255, 255)),
                         cv2.inRange(hsv, (170, 105, 145), (179, 255, 255)))
    green = cv2.inRange(hsv, (34, 90, 125), (92, 255, 255))
    red[-max(1, h // 4):, :] = 0
    green[:max(1, h // 4), :] = 0
    rp = _largest_bright_blob(red)
    gp = _largest_bright_blob(green)
    min_area = max(3, round(w * h * .002))
    if gp >= min_area and gp > rp * 1.25:
        return 'GREEN', gp
    if rp >= min_area and rp > gp * 1.6:
        return 'RED', rp
    return None, 0


def process_traffic_lights(width, height, image, previous_box=None):
    """Lampat keres, es allapotot ad vissza: (allapot, erosseg, doboz).

    Elozo lampafej-doboz felhasznalasa: ha a BMW mar all, a YOLO
    pillanatnyi kihagyasa ne tuntesse el a megfigyelt zold lampat.
    Csak egy YOLO altal VALOBAN megjelolt teruleten vizsgal szineket.
    """
    if image is None:
        return None, 0, previous_box
    frame = np.frombuffer(image, dtype=np.uint8).reshape(height, width, 4)
    bgr = frame[:, :, :3]

    boxes = []
    try:
        detections = yolo_general(bgr, verbose=False, imgsz=512,
                                  classes=[9], conf=0.30)
        for detection in detections:
            for box in detection.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                if x2-x1 < 4 or y2-y1 < 7 or (y1+y2) / 2 > height*.78:
                    continue
                boxes.append((x1, y1, x2, y2))
    except Exception as exc:
        print(f'[LAMPA YOLO] Felismeresi hiba: {exc}')

    # A korábban követett vagy a kép közepéhez közel eső lámpafej kiválasztása
    def score(b):
        x1, y1, x2, y2 = b
        cx = (x1+x2)/2
        cy = (y1+y2)/2
        center_error = abs(cx-width*.5) / max(width, 1)
        size_bonus = min(0.2, (x2-x1)*(y2-y1) / max(width*height, 1) * 4)
        track_bonus = 0.0
        if previous_box is not None:
            px = (previous_box[0] + previous_box[2])/2
            py = (previous_box[1] + previous_box[3])/2
            track_bonus = max(0., .35 - math.hypot(cx-px, cy-py)/max(width, height))
        return track_bonus + size_bonus - center_error

    chosen = max(boxes, key=score) if boxes else previous_box
    if chosen is None:
        return None, 0, None
    x1, y1, x2, y2 = chosen
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None, 0, None
    state, pixels = _read_lamp_color(bgr[y1:y2, x1:x2])
    return state, pixels, chosen


class LightStateTracker:
    """Piroshoz ket biztos kep, zoldhoz eleg egy felismeres.

    A zoldet nem lehet tobb masodperccel kesleltetni egy korabbi
    piros allapottal. Ismeretlen kepnel a korabbi pirosat nem oldjuk
    fel talalgatassal: biztonsagosan var a pozitiv zold detektalasra.
    """
    def __init__(self):
        self.confirmed = None
        self.candidate = None
        self.count = 0

    def reset(self):
        self.confirmed = None
        self.candidate = None
        self.count = 0

    def observe(self, detected):
        if detected == 'GREEN':
            self.confirmed = 'GREEN'
            self.candidate = 'GREEN'
            self.count = 1
        elif detected == 'RED':
            if self.candidate == 'RED':
                self.count += 1
            else:
                self.candidate = 'RED'
                self.count = 1
            if self.count >= LIGHT_CONFIRM_FRAMES:
                self.confirmed = 'RED'
        else:
            self.candidate = None
            self.count = 0
        return self.confirmed


def _norm_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def right_turn_entry_distance(x, y, intersection_center, incoming):
    """Hatralevo hossziranyu tavolsag a kozpontig; savoffsettol fuggetlen."""
    return ((intersection_center[0] - x) * incoming[0] +
            (intersection_center[1] - y) * incoming[1])


def _right_turn_body_to_pole_clearance(entry_m, lateral_m, radius_m,
                                       lamp_forward=-11.0, lamp_right=11.0):
    """BMW teglalapjanak tavolsaga a jobb elso lampaoszlop KOZEPEHEZ.

    Koordinatak: elore (a bejovo iranyban), jobbra (az auto jobb oldala).
    A kormanygeometria egy mintazott negyedkort ad. Az auto teljes hossza
    szamit, nem csupan a GPS-szel kovetett kozeppont.
    """
    nearest = float('inf')
    for deg in range(0, 91, 2):
        a = math.radians(deg)
        forward = -entry_m + radius_m * math.sin(a)
        right = lateral_m + radius_m * (1.0 - math.cos(a))
        df, dr = lamp_forward-forward, lamp_right-right
        # Auto hossztengelye es a ra meroleges jobb irany.
        along = df*math.cos(a) + dr*math.sin(a)
        across = -df*math.sin(a) + dr*math.cos(a)
        # 2.6m/1.2m felmeret mellett a tavolsag a jarmutest KULSEJETOL.
        nearest = min(nearest, math.hypot(max(0.0, abs(along)-2.6),
                                         max(0.0, abs(across)-1.2)))
    return nearest


def choose_right_turn_entry(x, y, intersection_center, incoming):
    """A járműtest méreteit is figyelembe vevő, lámpaoszlop-kikerülő jobbra kanyarodási belépési pont."""
    ux, uy = incoming
    right = (uy, -ux)
    lateral = ((x-intersection_center[0])*right[0] +
               (y-intersection_center[1])*right[1])
    radius = 2.93 / math.tan(LIGHT_RIGHT_TURN_STEER_RAD)
    candidates = []
    for n in range(145, 74, -2):  # 14.5..7.5m kozott 0.2 meteres lepesekkel
        entry = n / 10.0
        pole_clearance = _right_turn_body_to_pole_clearance(entry, lateral, radius)
        if pole_clearance < LIGHT_RIGHT_TURN_MIN_POLE_CLEARANCE_M:
            continue
        # A 90 fokos ív végpontjának illeszkedése a jobb oldali kimeneti sávhoz
        exit_lane_error = abs((-entry + radius) - (-LIGHT_RIGHT_TURN_OUT_LANE_M))
        if exit_lane_error > 3.0:
            continue
        candidates.append((exit_lane_error, -pole_clearance, entry, pole_clearance))
    if not candidates:
        return None, 0.0
    _, _, entry, clear = min(candidates)
    return entry, clear


def right_turn_exit_waypoint(intersection_center, incoming):
    """A bejovovel 90 fokot bezaro kimeneti, jobb oldali sav pontja."""
    ux, uy = incoming
    out_x, out_y = uy, -ux   # jobbra (oramutato jarasanak iranyaban)
    right_x, right_y = out_y, -out_x
    cx, cy = intersection_center
    return (cx + LIGHT_RIGHT_TURN_OUT_FORWARD_M * out_x + LIGHT_RIGHT_TURN_OUT_LANE_M * right_x,
            cy + LIGHT_RIGHT_TURN_OUT_FORWARD_M * out_y + LIGHT_RIGHT_TURN_OUT_LANE_M * right_y)


def left_turn_exit_lane(road_map, intersection_center, incoming):
    """A balra kanyar utani, HELYES iranyu belso SUMO-savat keresi.

    A kimeneti sav kb. 2.7 m-rel van a sarga kozepvonaltol jobbra.
    Ez a pont a kivant savtengely kozelebe esik, nem az ut kozepere.
    """
    if road_map is None:
        return None
    ux, uy = incoming
    out_x, out_y = -uy, ux  # 90 fokkal balra
    # A kimeneti haladas jobb oldala = a beerkezo irany.
    right_x, right_y = out_y, -out_x
    lane_offset = LEFT_TURN_INNER_LANE_CENTER_M
    probe_x = intersection_center[0] + 25.0*out_x + lane_offset*right_x
    probe_y = intersection_center[1] + 25.0*out_y + lane_offset*right_y
    heading = math.atan2(out_y, out_x)
    match = road_map.nearest(probe_x, probe_y, heading, max_distance=3.5)
    if match is None:
        return None
    lane = match[0]
    # Irányellenőrzés a kimeneti sáv tengelyéhez képest
    distance, progress, _, lane_heading = lane.project(probe_x, probe_y)
    alignment = out_x*lane_heading[0] + out_y*lane_heading[1]
    if distance > 3.5 or alignment < 0.75:
        return None
    return lane


def left_turn_exit_target(road_map, lane, x, y, lookahead_m=7.0):
    """Előretekintő célpont kis, sávon belüli jobb oldali korrekcióval."""
    target, _ = road_map.lookahead(lane, x, y, lookahead_m)
    _, _, _, heading = lane.project(target[0], target[1])
    right = (heading[1], -heading[0])
    return (target[0] + right[0]*LEFT_TURN_LANE_RIGHT_BIAS_M,
            target[1] + right[1]*LEFT_TURN_LANE_RIGHT_BIAS_M)


# ==========================================
# ÜTKÖZÉSELKERÜLÉS (COLLISION DETECTION)
# ==========================================

# LiDAR akadályészlelés és SVD-alapú szalagkorlát-szűrés paraméterei
LIDAR_CORRIDOR_HALF_WIDTH_M = 1.45
LIDAR_CLUSTER_MIN_WIDTH_M = 0.26
LIDAR_MAX_DETECT_DISTANCE_M = 24.0
LIDAR_EMERGENCY_MARGIN_M = 1.5
LIDAR_BRAKE_DECEL_MSS = 4.0
LIDAR_GREEN_INTERSECTION_MAX_KMH = 20.0
LIDAR_GUARDRAIL_MIN_LENGTH_M = 4.5
LIDAR_GUARDRAIL_EDGE_OFFSET_M = 1.0
LIDAR_GREEN_CONFIRM_FRAMES = 2
LIDAR_STOP_THRESHOLD_M = 3.0
LIDAR_GUARDRAIL_CRITICAL_DISTANCE_M = 1.5
LIDAR_LANE_CHANGE_PATH_HORIZON_M = 5.5
LIDAR_MANEUVER_CORRIDOR_M = 1.30
LIDAR_MANEUVER_GUARDRAIL_LENGTH_M = 2.7
LIDAR_MANEUVER_NEAR_LIMIT_M = 2.2
LIDAR_MANEUVER_CLEARANCE_M = 1.25
LIDAR_MANEUVER_CONFIRM_FRAMES = 2



def _lidar_is_longitudinal_guardrail(cluster):
    """Hosszanti, keskeny szalagkorlát-klaszter azonosítása SVD/PCA alakvizsgálattal."""
    if len(cluster) < 6:
        return False
    xy = np.array([(p[1], p[2]) for p in cluster], dtype=float)
    center = xy.mean(axis=0)
    if abs(center[1]) < LIDAR_GUARDRAIL_EDGE_OFFSET_M:
        return False
    # A jármű közvetlen közelében lévő pontcsoportokat nem szűrjük ki korlátként
    if (xy[:, 0].min() < LIDAR_GUARDRAIL_CRITICAL_DISTANCE_M and
            (abs(xy[:, 1]) < 1.05).any()):
        return False
    matrix = xy - center
    # Főkomponens-elemzés (SVD) a főtengely irányának és szórásának meghatározásához
    _, singular_values, direction = np.linalg.svd(matrix, full_matrices=False)
    axis = direction[0]
    long_length = float(np.ptp(matrix @ axis))
    transverse = float(np.percentile(np.abs(matrix @ direction[1]), 90))
    mostly_parallel = abs(axis[0]) >= 0.65
    return (mostly_parallel and long_length >= LIDAR_GUARDRAIL_MIN_LENGTH_M
            and transverse <= 0.42 and
            (singular_values[1] / max(singular_values[0], 1e-8)) < 0.18)


def _lidar_path_distance(forward, lateral, steer, horizon_m=12.0):
    """Pont távolsága a tervezett köríves pályától a LiDAR síkjában."""
    k = math.tan(steer) / 2.93 if steer is not None else 0.0
    if abs(k) < 0.008:
        return abs(lateral)
    best = math.hypot(forward, lateral)
    # Mintavételezés a megadott előretekintési horizont mentén
    for n in range(1, int(horizon_m / 0.25) + 1):
        distance = n * 0.25
        along = math.sin(k * distance) / k
        side = -(1.0-math.cos(k*distance)) / k
        best = min(best, math.hypot(forward-along, lateral-side))
    return best



def _lidar_is_short_roadside_rail(cluster, planned_steer, horizon):
    """Rövidebb, út menti korlátszegmens azonosítása manőverek közben."""
    if len(cluster) < 5:
        return False
    xy = np.array([(p[1], p[2]) for p in cluster], dtype=float)
    if (float(xy[:,0].min()) <= LIDAR_MANEUVER_NEAR_LIMIT_M or
            float(np.min(np.abs(xy[:,1]))) < 1.25):
        return False
    mat = xy-xy.mean(axis=0)
    _, singular, direction = np.linalg.svd(mat, full_matrices=False)
    length = float(np.ptp(mat @ direction[0]))
    thickness = float(np.percentile(np.abs(mat @ direction[1]), 90))
    # Csak a haladási iránnyal párhuzamos, keskeny klaszterek szűrhetők ki
    aligned = abs(float(direction[0,0])) > 0.70
    return (aligned and length >= LIDAR_MANEUVER_GUARDRAIL_LENGTH_M
            and thickness < 0.26 and singular[1]/max(singular[0], 1e-8) < 0.15)


def process_lidar_data(sick_width, sick_range, sick_fov, sick_data, planned_steer=None, lane_change_active=False):
    """Akkor ad vissza akadalyjelzest, ha az auto TENYLEGES palyajan van targy.

    Elobb a teljes +-5m-es zonaban klaszterez, majd a hosszu, vekony korlatot
    kiszuri, es vegul ellenorzi a palya szerinti szelesseget. A 3.5 meteren
    beluli, az auto elejenel levo akadaly veszhelyzet marad.
    """
    global obstacle_dist
    obstacle_dist = 0.0
    if sick_data is None or sick_width <= 1 or sick_fov <= 0:
        return UNKNOWN
    cap = (min(LIDAR_MAX_DETECT_DISTANCE_M, float(sick_range))
           if sick_range > 0 else LIDAR_MAX_DETECT_DISTANCE_M)
    points = []
    for i in range(min(int(sick_width), len(sick_data))):
        r = float(sick_data[i])
        if not math.isfinite(r) or not (0.25 < r < cap):
            continue
        a = (i/(sick_width-1.0)-0.5)*sick_fov
        forward, lateral = r*math.cos(a), r*math.sin(a)
        if forward <= 0.4 or abs(lateral) > 5.0:
            continue
        points.append((i, forward, lateral, a))

    clusters = []
    current = []
    for point in points:
        if current and (point[0] > current[-1][0]+1 or
                        abs(point[1]-current[-1][1]) > 2.2 or
                        abs(point[2]-current[-1][2]) > 0.9):
            clusters.append(current)
            current = []
        current.append(point)
    if current:
        clusters.append(current)

    detected = []
    for cluster in clusters:
        # Hossziranyu, savszeli barrier. Az iv mellett marad; nem auto.
        if _lidar_is_longitudinal_guardrail(cluster):
            continue
        if lane_change_active and _lidar_is_short_roadside_rail(
                cluster, planned_steer, LIDAR_LANE_CHANGE_PATH_HORIZON_M):
            continue
        dangerous = []
        for pt in cluster:
            _, fwd, lat, ang = pt
            horizon = (LIDAR_LANE_CHANGE_PATH_HORIZON_M if lane_change_active else 8.0)
            path_distance = _lidar_path_distance(fwd, lat, planned_steer, horizon_m=horizon)
            # A jármű közvetlen előterében lévő akadályok megőrzése
            if fwd < 4.5 and abs(lat) < 0.85:
                path_distance = min(path_distance, abs(lat))
            corridor = (LIDAR_MANEUVER_CORRIDOR_M if lane_change_active
                        else LIDAR_CORRIDOR_HALF_WIDTH_M)
            if path_distance <= corridor:
                dangerous.append((fwd, ang))
        if not dangerous:
            continue
        width = max(p[2] for p in cluster)-min(p[2] for p in cluster)
        near = min(d for d, _ in dangerous)
        # Manőver közben a járműtesten kívül eső keskeny oszlopok figyelmen kívül hagyása
        median_lateral = float(np.median([pt[2] for pt in cluster]))
        if (lane_change_active and near > LIDAR_MANEUVER_NEAR_LIMIT_M and
                abs(median_lateral) > 1.45 and width < 0.42):
            continue
        # A kozeli, valos akadaly minimalis merettel is azonnal szamit.
        if ((len(dangerous) >= 3 and width >= LIDAR_CLUSTER_MIN_WIDTH_M)
                or (near < 3.0 and len(dangerous) >= 2)):
            detected.append((near, sum(a for _, a in dangerous)/len(dangerous)))

    if not detected:
        return UNKNOWN
    obstacle_dist, obstacle_angle = min(detected, key=lambda item: item[0])
    return obstacle_angle


# ==========================================
# KIJELZŐK FRISSÍTÉSE (UPDATE DISPLAYS)
# ==========================================


def lidar_maneuver_speed_limit(distance_m, speed_kmh):
    """Kompatibilis wrapper: nem ad STOP parancsot 3 meteren tul.

    A manoveres korlat-/tabla-szures tovabbra is a process_lidar_data-ban van.
    """
    return lidar_three_meter_speed_cap(distance_m), distance_m <= LIDAR_STOP_THRESHOLD_M


def update_speedometer(driver, display, speedometer_image, gps):
    """Frissíti a grafikus sebességmérőt és kiírja a GPS koordinátákat a műszerfalra."""
    NEEDLE_LENGTH = 50.0
    display.imagePaste(speedometer_image, 0, 0, False)
    
    current_speed = driver.getCurrentSpeed()
    if math.isnan(current_speed): current_speed = 0.0
        
    # Sebességmérő mutatójának elforgatása (trigonometria)
    alpha = current_speed / 260.0 * 3.72 - 0.27
    x = -NEEDLE_LENGTH * math.cos(alpha)
    y = -NEEDLE_LENGTH * math.sin(alpha)
    display.setColor(0xFFFFFF)
    display.drawLine(100, 95, 100 + int(x), 95 + int(y))

    txt = ""
    coords = gps.getValues()
    speed_ms = gps.getSpeed()
    gps_speed = speed_ms * 3.6
    txt = "GPS coords: X:" + str(coords[0])[:5] + " Z:" + str(coords[2])[:5]
    display.drawText(txt, 10, 130)
    txt = "GPS speed:  " + str(gps_speed)[:5] + " km/h"
    display.drawText(txt, 10, 140)

def update_radars(disp_front, disp_back, sick_data, sick_width, sick_fov, sick_back_data, sick_back_width, sick_back_fov):
    """Kirajzolja a Lidar szenzorok (első és hátsó) pontfelhő adatait egy felülnézeti radar képernyőre."""
    max_draw_range = 20.0
    
    # Elülső radar rajzolása
    if disp_front:
        disp_front.setColor(0x000000)
        disp_front.fillRectangle(0, 0, disp_front.getWidth(), disp_front.getHeight())
        
        cx = disp_front.getWidth() / 2
        cy = disp_front.getHeight() - 5 
        
        disp_front.setColor(0x00FF00) # Autó pozíciója
        disp_front.fillRectangle(int(cx)-2, int(cy)-2, 4, 4)
        
        scale = (disp_front.getHeight() - 10) / max_draw_range

        if sick_data and sick_width > 0:
            disp_front.setColor(0xFF0000) # Akadályok (piros)
            for j in range(len(sick_data)):
                r = sick_data[j]
                if 0.2 < r < max_draw_range:
                    angle = (j / float(sick_width)) * sick_fov - (sick_fov / 2.0)
                    x = cx - math.sin(angle) * r * scale
                    y = cy - math.cos(angle) * r * scale
                    if 0 <= x < disp_front.getWidth() and 0 <= y < disp_front.getHeight():
                        disp_front.drawPixel(int(x), int(y))

    # Hátsó radar rajzolása
    if disp_back:
        disp_back.setColor(0x000000)
        disp_back.fillRectangle(0, 0, disp_back.getWidth(), disp_back.getHeight())
        
        cx = disp_back.getWidth() / 2
        cy = 5 
        
        disp_back.setColor(0x00FF00)
        disp_back.fillRectangle(int(cx)-2, int(cy)-2, 4, 4)
        
        scale = (disp_back.getHeight() - 10) / max_draw_range

        if sick_back_data and sick_back_width > 0:
            disp_back.setColor(0x0000FF) # Hátsó akadályok (kék)
            for j in range(len(sick_back_data)):
                r = sick_back_data[j]
                if 0.2 < r < max_draw_range:
                    angle = (j / float(sick_back_width)) * sick_back_fov - (sick_back_fov / 2.0)
                    x = cx - math.sin(angle) * r * scale
                    y = cy + math.cos(angle) * r * scale 
                    if 0 <= x < disp_back.getWidth() and 0 <= y < disp_back.getHeight():
                        disp_back.drawPixel(int(x), int(y))


# ==========================================
# PID SZABÁLYOZÓ (PID CONTROLLER)
# ==========================================

def applyPID(yellow_line_angle):
    """
    Arányos (P) sávtartó szabályozó a kiszámított kormányszög-eltérés alapján.
    Megjegyzés: az oldValue és integral ciklus eleji nullázása miatt a kimenet
    normál ciklusban u = (KP + KI + KD) * e = 1.838 * e, reset utáni első
    ciklusban u = (KP + KI) * e = 0.256 * e.
    """
    global KP, KI, KD, PID_need_reset, oldValue, integral
    
    # Ciklusok közötti állapotváltozók alaphelyzetbe állítása
    oldValue = 0.0
    integral = 0.0
    
    # PID alaphelyzetbe állítása hirtelen változás (pl. sávváltás befejezése) esetén
    if PID_need_reset:
        oldValue = yellow_line_angle
        integral = 0.0
        PID_need_reset = False

    # Ha a szög előjelet vált, nullázzuk az integrált, hogy megelőzzük a túllövést
    signbit_yellow = 1 if yellow_line_angle < 0 else 0
    signbit_old = 1 if oldValue < 0 else 0
    if signbit_yellow != signbit_old: integral = 0.0

    diff = yellow_line_angle - oldValue
    if (integral < 30 and integral > -30): integral += yellow_line_angle

    oldValue = yellow_line_angle
    return KP * yellow_line_angle + KI * integral + KD * diff


# ==========================================
# FŐ CIKLUS (CORE FUNCTION)
# ==========================================


# ======================================================================
# KERESZTEZODESI ELSOBBSEGADAS - Webots/SUMO forgalmi pillanatkep alapjan
# ======================================================================
import json

# A supervisor ugyanebbe a 'controllers' konyvtarba irja a helyzetjelentest.
PRIORITY_SNAPSHOT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'priority_traffic.json'
)

# Videohoz megjelenitett, a BMW kamera-altal megerositett jelzes.
VIDEO_LIGHT_STATUS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'traffic_light_video_status.json'
)


PRIORITY_JUNCTIONS = {
    'Second_Normal': (-45.0, 45.0),       # STOP - SUMO 17-es keresztezodes
    'Main_Light': (45.0, -45.0),          # jelzolampas - balra kanyarodok ellenorzese
}

# A 17-es keresztezodes utfelulete 21.5 m szeles, a STOP-vonal
# a kozepvonalatol 10.75 m-re van. A BMW kozepenel 3.6 m-rel elobb
# megallva az elso lokharito meg a vonal elott marad.
STOP_CENTER_OFFSET_M = 14.35
STOP_BRAKE_DECEL_MSS = 3.5
STOP_MIN_HOLD_S = 1.0
PRIORITY_CLEAR_CONFIRM_S = 0.8
PRIORITY_GAP_S = 6.5
PRIORITY_DATA_MAX_AGE_S = 3.0


def _priority_classify(dx, dy):
    if abs(dx) > abs(dy):
        return 'E' if dx > 0 else 'W'
    return 'N' if dy > 0 else 'S'


def _priority_incoming_direction(approach):
    return {'N': (0.0, -1.0), 'S': (0.0, 1.0),
            'E': (-1.0, 0.0), 'W': (1.0, 0.0)}[approach]


class JunctionPriorityController:
    """KRESZ-jellegű, konzervatív kereszteződési elsőbbségadás.

    Az elavult vagy hiányzó szimulált V2V forgalmi adatot nem tekinti szabadnak.
    """
    def __init__(self):
        self.junction_id = None
        self.approach = None
        self.state = 'IDLE'
        self.required_stop = False
        self.required_yield = False
        self.hold_seconds = 0.0
        self.clear_seconds = 0.0
        self.last_printed = None
        self.snapshot = None
        self.signs_seen = {}
        self.turn_decision = 'STRAIGHT'

    def observe_sign(self, kind, x, y, yaw, sim_time=None):
        """A felismert tábla helyét a legközelebbi releváns csomóponthoz köti."""
        if kind not in ('STOP', 'YIELD'):
            return False
        for jid, (cx, cy) in PRIORITY_JUNCTIONS.items():
            # A Main_Light lampas csomopont: ide a STOP/YIELD YOLO
            # talalatat nem rendeljuk automatikusan. Ott a jelzolampa,
            # illetve balra kanyarodaskor a szembejovo forgalom dont.
            if jid == 'Main_Light':
                continue
            dx, dy = x-cx, y-cy
            distance = math.hypot(dx, dy)
            if not (12.0 < distance < 70.0):
                continue
            approach = _priority_classify(dx, dy)
            tx,ty = _priority_incoming_direction(approach)
            lateral = abs(dx) if approach in ('N', 'S') else abs(dy)
            alignment = math.cos(yaw)*tx + math.sin(yaw)*ty
            if lateral > 12.0 or alignment < 0.65:
                continue
            # A táblafelismerés az elsődleges bemenet a STOP/YIELD szabályhoz.
            old = self.signs_seen.get((jid, approach))
            if old is None or old[0] != kind:
                self._log(f'YOLO tabla aktiv: {kind} ({jid}, {approach})')
            self.signs_seen[(jid, approach)] = (kind, sim_time)
            return True
        return False

    def _log(self, msg):
        if msg != self.last_printed:
            print('[ELSOBBSEG] ' + msg)
            self.last_printed = msg

    def _vehicles(self):
        now = time.time()
        # Minden vezérlési ciklusban friss forgalmi pillanatképet olvasunk
        try:
            with open(PRIORITY_SNAPSHOT_PATH, 'r', encoding='utf-8') as f:
                self.snapshot = json.load(f)
        except (OSError, ValueError, TypeError):
            self.snapshot = None
        if not isinstance(self.snapshot, dict):
            return None
        if now - self.snapshot.get('wall_time', 0.0) > PRIORITY_DATA_MAX_AGE_S:
            return None
        return self.snapshot.get('vehicles', None)

    @staticmethod
    def _ego_trajectory(cx, cy, approach, maneuver, t):
        """BMW becsult 2D palyaja ha most indul az elsobbsegadas helyerol.

        Nagy biztonsagi rahagyassal modellezett, alacsony (kb. 11 km/h)
        keresztezodesi atmenet. A megvalosulas GPS-es kanyarodasa elterhet,
        ezert a valodi LiDAR veszelyfek sosem kapcsol ki.
        """
        ux, uy = _priority_incoming_direction(approach)
        rx, ry = uy, -ux
        # A ket sav kozeppontja a kozponttol kb. 2.7 es 8.1 meterre van.
        lane = 7.8 if maneuver == 'RIGHT' else (2.8 if maneuver == 'LEFT' else 7.8)
        # Lassu indulassal szamolunk; 5-7 masodpercig az athaladas relevans.
        if t < 1.5:
            distance = 1.05 * t * t
        else:
            distance = 2.3625 + 3.15 * (t - 1.5)
        if maneuver == 'RIGHT':
            before = 14.35 - 11.0
            radius = 5.8
            bend_len = math.pi * radius / 2.0
            if distance <= before:
                fwd, side = -14.35 + distance, lane
            elif distance <= before + bend_len:
                ang = (distance-before) / radius
                # x,y a bejovo irany, illetve a jobboldal bazisaban
                fwd = -11.0 + radius * math.sin(ang)
                side = lane + radius * (1.0-math.cos(ang))
            else:
                fwd = -11.0 + radius
                side = lane + radius + (distance-before-bend_len)
            return cx + ux*fwd + rx*side, cy + uy*fwd + ry*side
        if maneuver == 'LEFT':
            # A balra kanyarodo a belso savbol a szembejovo-agat is keresztezi.
            if distance < 12.0:
                fwd, side = -14.35 + distance, lane
            else:
                a = min(math.pi/2, (distance-12.0)/12.0 * math.pi/2)
                fwd = -2.35 + 6.0*math.sin(a)
                side = lane - 12.0*(1.0-math.cos(a)) - max(0.0, distance-24.0)
            return cx+ux*fwd+rx*side, cy+uy*fwd+ry*side
        return (cx+ux*(-14.35+distance)+rx*lane,
                cy+uy*(-14.35+distance)+ry*lane)

    def _traffic_clear(self, junction_id, ego_approach, must_stop, must_yield=False,
                       decision='STRAIGHT'):
        cars = self._vehicles()
        if cars is None:
            return False, 'nincs friss SUMO-adat'
        cx, cy = PRIORITY_JUNCTIONS[junction_id]
        maneuver = decision if decision in ('STRAIGHT', 'LEFT', 'RIGHT') else 'STRAIGHT'
        if not (must_stop or must_yield) and maneuver != 'LEFT':
            return True, 'nincs elsobbsegi konfliktus'

        # A BMW tervezett pályájának összevetése a környező járművek előrevetített pályájával
        for car in cars:
            try:
                car_x, car_y = float(car['x']), float(car['y'])
                dx, dy = car_x-cx, car_y-cy
                radius = math.hypot(dx, dy)
                if radius > 75.0:
                    continue
                speed = max(0.0, float(car.get('speed', 0.0)))
                heading = math.radians(float(car.get('angle', 0.0)))
                vx, vy = math.sin(heading), math.cos(heading)
                towards = (cx-car_x)*vx + (cy-car_y)*vy
                # A csomoponttol tavolodo jarmu nem keresztezi a tervezett
                # kanyarodo savot, kiveve ha meg nagyon kozel van hozza.
                if radius > 16.0 and towards < -0.25*radius:
                    continue
                # A SUMO-jarmu adatai lehetnek kulonbozo hosszusagu autok.
                width = max(1.5, min(3.0, float(car.get('width', 2.0))))
                clearance = 1.2 + 0.5 * (2.05 + width)
                # Konzervativabb tartalek a mar a csomopontban allo autoknal.
                if speed < 0.25:
                    clearance += 0.6
                for k in range(0, 15):
                    t = k * 0.5
                    ego_x, ego_y = self._ego_trajectory(cx, cy, ego_approach, maneuver, t)
                    other_x = car_x + vx * speed * t
                    other_y = car_y + vy * speed * t
                    # Nem extrapolaljuk az autot 6-7 masodpercig egyenes
                    # vonalban, ha mar a csomopontban fordul: ilyenkor
                    # inkabb a jelenlegi helyzetehez kozel maradunk.
                    if radius < 13.0 and t > 2.5:
                        continue
                    if math.hypot(other_x-ego_x, other_y-ego_y) < clearance:
                        return False, (f"valos palyakonfliktus: {car['id']} "
                                       f"({t:.1f} s, {radius:.0f} m a kozponttol)")
                # Ha a kocsi a BMW megkezdendo IVE menten all, akkor nincs
                # hely indulni akkor sem, ha a mozgasvektorat nem tudjuk.
                if speed < 0.25 and radius < 20.0:
                    for k in range(15):
                        ex, ey = self._ego_trajectory(cx, cy, ego_approach, maneuver, k*.5)
                        if math.hypot(car_x-ex, car_y-ey) < clearance:
                            return False, f"jarmu a tervezett savban: {car['id']}"
            except (KeyError, TypeError, ValueError):
                # Ismeretlen, hibas SUMO-jarmuadat nem alap egy teves
                # 'szabad' jelzeshez.
                return False, 'hibas SUMO-jarmuadat'
        return True, 'szabad a tervezett kanyarodasi palya'

    def update(self, x, y, yaw, speed_kmh, decision, dt, sim_time=None):
        if decision in ('STRAIGHT', 'LEFT', 'RIGHT'):
            self.turn_decision = decision
        result = {'junction_id': self.junction_id, 'allow_turn': True,
                  'speed_cap': None, 'hold_brake': False, 'state': self.state}

        if self.state == 'GO':
            cx, cy = PRIORITY_JUNCTIONS[self.junction_id]
            if math.hypot(x-cx, y-cy) > 48.0:
                self.state, self.junction_id, self.approach = 'IDLE', None, None
                self.last_printed = None
            return result

        if self.junction_id is None:
            closest = None
            for jid, (cx,cy) in PRIORITY_JUNCTIONS.items():
                dx, dy = x - cx, y - cy
                radius = math.hypot(dx, dy)
                if radius > 50.0 or radius < 8.0:
                    continue
                approach = _priority_classify(dx, dy)
                toward_x, toward_y = _priority_incoming_direction(approach)
                forward_alignment = math.cos(yaw)*toward_x + math.sin(yaw)*toward_y
                lateral = abs(dy) if approach in ('E','W') else abs(dx)
                if lateral > 12.0 or forward_alignment < 0.70:
                    continue
                detected = self.signs_seen.get((jid, approach))
                if detected is not None and sim_time is not None and detected[1] is not None:
                    if sim_time - detected[1] > 20.0:
                        detected = None
                kind = detected[0] if detected else None
                fallback_stop = (MAP_STOP_FALLBACK and jid == 'Second_Normal'
                                 and approach in ('N', 'S'))
                must_stop = kind == 'STOP' or (kind is None and fallback_stop)
                # Lampanal a zoldon jobbra/egyenesen halado BMW-t
                # nem blokkolhatja a kizarolag balra fordulashoz tartozo
                # elsobbsegi vizsgalat. STOP/YIELD csak tabla alapjan.
                must_yield = (kind == 'YIELD' and jid != 'Main_Light') or (jid == 'Main_Light' and decision == 'LEFT')
                if not must_stop and not must_yield:
                    continue
                if closest is None or radius < closest[0]:
                    closest = (radius, jid, approach, must_stop, kind == 'YIELD')
            if closest is None:
                return result
            _, self.junction_id, self.approach, self.required_stop, self.required_yield = closest
            self.state = 'STOP_APPROACH' if self.required_stop else 'YIELD_APPROACH'
            self.hold_seconds = 0.0
            self.clear_seconds = 0.0
            self.last_printed = None
            self._log(f"{self.junction_id} {self.approach}: " +
                      ('STOP - kotelezo megallas' if self.required_stop else 'ELSOBBSEGADAS - keresztforgalom / balra kanyarodas'))

        jid, approach = self.junction_id, self.approach
        cx,cy = PRIORITY_JUNCTIONS[jid]
        outward_x, outward_y = (-_priority_incoming_direction(approach)[0],
                                -_priority_incoming_direction(approach)[1])
        dist_to_center_along = (x-cx)*outward_x + (y-cy)*outward_y
        dist_to_stop = dist_to_center_along - STOP_CENTER_OFFSET_M
        result['junction_id'] = jid
        result['state'] = self.state
        result['allow_turn'] = False

        if self.state == 'STOP_APPROACH':
            # Lassitas a fektav alapjan, a kocsi KOZEPE kb. a tabla vonalaban all meg.
            remaining = max(0.0, dist_to_stop - 0.55)
            v_limit = math.sqrt(2.0*STOP_BRAKE_DECEL_MSS*remaining)*3.6
            result['speed_cap'] = min(32.0, v_limit)
            if dist_to_stop <= 1.05:
                result['speed_cap'] = 0.0
                result['hold_brake'] = True
                if abs(speed_kmh) <= 0.65:
                    self.state = 'STOP_WAIT'
                    self._log('Teljes megallas megtortent; keresztforgalom figyelese')
            return result

        clear, reason = self._traffic_clear(jid, approach, self.required_stop, self.required_yield,
                                            self.turn_decision)
        if self.state == 'STOP_WAIT':
            result['speed_cap'] = 0.0
            result['hold_brake'] = True
            if abs(speed_kmh) <= 0.65:
                self.hold_seconds += dt
            else:
                self.hold_seconds = 0.0
            self.clear_seconds = self.clear_seconds+dt if clear else 0.0
            if not clear:
                self._log('Varakozas: ' + reason)
            if self.hold_seconds >= STOP_MIN_HOLD_S and self.clear_seconds >= PRIORITY_CLEAR_CONFIRM_S:
                self.state = 'GO'
                result.update({'speed_cap': None, 'hold_brake': False, 'allow_turn': True, 'state': 'GO'})
                self._log('Elsobbseg megadva - INDULAS')
            return result

        if self.state == 'YIELD_APPROACH':
            # Elsőbbségadás: szabad pálya esetén áthaladás, konfliktusnál megállás a stopvonal előtt
            if clear:
                self.clear_seconds += dt
                result['speed_cap'] = 27.0 if dist_to_stop < 9.0 else None
                if self.clear_seconds >= PRIORITY_CLEAR_CONFIRM_S and dist_to_stop <= 6.0:
                    self.state = 'GO'
                    result.update({'speed_cap': None, 'hold_brake': False, 'allow_turn': True, 'state': 'GO'})
                    self._log('Szabad balra fordulni')
            else:
                self.clear_seconds = 0.0
                remaining = max(0.0, dist_to_stop - 0.55)
                result['speed_cap'] = min(25.0, math.sqrt(2.0*STOP_BRAKE_DECEL_MSS*remaining)*3.6)
                if dist_to_stop <= 1.05:
                    result['speed_cap'] = 0.0
                    result['hold_brake'] = True
                self._log('Elsobbsegadas balra: ' + reason)
            return result

        return result


# =============================================================
# KÉTIRÁNYÚ SÁVVÁLTÁS ÉS FORGALMI RÉSELLENŐRZÉS
# =============================================================
MERGE_DURATION_S = 4.5
MERGE_MAX_KMH = 24.0
MERGE_START_MAX_KMH = 26.0
MERGE_SNAPSHOT_MAX_AGE_S = 1.5
MERGE_SNAPSHOT_SIM_AGE_S = 0.8
MERGE_SNAPSHOT_WALL_HARD_LIMIT_S = 15.0
MERGE_CLEAR_CONFIRM_S = 0.6
MERGE_REAR_MIN_M = 13.0
MERGE_FRONT_MIN_M = 14.0
MERGE_REAR_HEADWAY_S = 1.4
MERGE_FRONT_HEADWAY_S = 1.4
MERGE_EXTRA_M = 4.0
MERGE_EARLY_ABORT_FRACTION = 0.35
MERGE_LOOKAHEAD_M = 10.0

# Jobbra sávváltás geometriai és időzítési korlátai
RIGHT_MERGE_JUNCTION_LIMIT_M = 17.0
RIGHT_MERGE_MIN_REMAINING_M = 11.0
RIGHT_MERGE_CONFIRM_S = 0.20
RIGHT_MERGE_MAX_SPEED_KMH = 26.0

# Balra sávváltás geometriai és időzítési korlátai
LEFT_MERGE_JUNCTION_LIMIT_M = 17.0
LEFT_MERGE_MIN_REMAINING_M = 11.0
LEFT_MERGE_CONFIRM_S = 0.20


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


def _ease(t):
    t = min(1.0, max(0.0, t))
    return t*t*t*(t*(t*6.0-15.0)+10.0)


def _position_speed(car):
    return float(car['x']), float(car['y']), max(0.0, float(car.get('speed', 0.0)))


class SafeLaneChange:
    """Kétirányú biztonságos sávváltási állapotgép és forgalmi résellenőrzés."""
    def __init__(self, snapshot_path):
        self.snapshot_path = snapshot_path
        self.direction = None
        self.state = 'IDLE'   # IDLE, WAIT, ACTIVE, ABORT, FINISH
        self.source = None
        self.target = None
        self.start_time = None
        self.clear_for = 0.0
        self.target_stable = 0
        self.abort_from = 0.0
        self.abort_time = None
        self.last_reason = None
        self.last_print = -1e9
        self._snapshot = None

    def _message(self, text, now):
        if text != self.last_reason and (now-self.last_print > 0.7):
            print('[SAVVALTAS] ' + text)
            self.last_reason = text
            self.last_print = now

    def request(self, direction):
        if direction not in ('LEFT', 'RIGHT'):
            return
        if self.state == 'IDLE':
            self.direction = direction
            self.state = 'WAIT'
            self.clear_for = 0.0
            self.source = self.target = None
            self.last_reason = None

    def cancel_pending(self):
        if self.state == 'WAIT':
            self.reset()

    def reset(self):
        self.direction = None
        self.state = 'IDLE'
        self.source = self.target = None
        self.start_time = None
        self.abort_time = None
        self.target_stable = 0
        self.clear_for = 0.0
        self.last_reason = None

    def _read_cars(self, sim_time=None):
        try:
            with open(self.snapshot_path, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
            if not isinstance(data, dict) or not isinstance(data.get('vehicles'), list):
                return None
            wall_age = time.time()-float(data.get('wall_time', 0.0))
            if wall_age < -1.0 or wall_age > MERGE_SNAPSHOT_WALL_HARD_LIMIT_S:
                return None
            # Webots lassított futásánál 200 ms szimulációs idő >1.5 s
            # VALÓS idő is lehet. A két supervisor SZIMULÁCIÓS órája
            # ilyenkor fontosabb, mint a wall clock.
            if sim_time is not None and 'simulation_time' in data:
                sim_age = sim_time-float(data['simulation_time'])
                if not (-0.5 <= sim_age <= MERGE_SNAPSHOT_SIM_AGE_S):
                    return None
            elif wall_age > MERGE_SNAPSHOT_MAX_AGE_S:
                return None
            return data['vehicles']
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def check_gap(self, cars, target_lane, x, y, yaw, ego_kmh,
                  horizon=MERGE_DURATION_S, road_map=None):
        """A célsáv összes, irányban egyező autójának várható hosszanti helyzete.

        Térbeli ÉS időbeli ellenőrzés: az autó jelenleg lehet 30 m-rel hátul,
        de egy 4.5 s-os sávváltás végére a BMW mellett is lehet.
        """
        if cars is None:
            return False, 'nincs friss SUMO-forgalmi adat'
        ego_proj = target_lane.project(x, y)
        _, ego_s, _, heading = ego_proj
        ego_ms = max(0.0, ego_kmh/3.6)
        for car in cars:
            try:
                if str(car.get('id', '')).startswith('webotsVehicle'):
                    continue
                vx, vy, speed_ms = _position_speed(car)
                distance, car_s, _, tangent = target_lane.project(vx, vy)
                # Azonos cél-sáv, vagy a sáv közvetlen környezete; az egyedi
                # SUMO-lane ID az elsődleges, mert a párhuzamos sávok közeliek.
                car_lane_id = str(car.get('lane', ''))
                same_lane = car_lane_id == target_lane.id
                linked = False
                if road_map is not None and not same_lane:
                    linked_lane = road_map.lanes.get(car_lane_id)
                    if linked_lane is not None:
                        if target_lane.id in road_map.successors.get(car_lane_id, []):
                            # Az elozo utcsatlakozasrol meg gyorsan erkezhet
                            # a cel-savba auto: a 85m-es pontozas elnezne.
                            _, preceding_s, _, tangent = linked_lane.project(vx, vy)
                            car_s = -(linked_lane.length - preceding_s)
                            linked = True
                        elif car_lane_id in road_map.successors.get(target_lane.id, []):
                            # A cel-sav utani utreszen mar elol halad.
                            _, next_s, _, tangent = linked_lane.project(vx, vy)
                            car_s = target_lane.length + next_s
                            linked = True
                if not (same_lane or linked or distance <= 1.8):
                    # A SUMO pillanatkepben lehet masik edge-en szereplo,
                    # de fizikailag egyenes iranyban erkezo auto is.
                    # A cel-sav elejenek hatracsatolt egyenes szakasza.
                    start_pt, start_heading = target_lane.at(0.0)
                    vec = (vx-start_pt[0], vy-start_pt[1])
                    projected = _dot(vec, start_heading)
                    across = abs(vec[0]*start_heading[1]-vec[1]*start_heading[0])
                    if (-70.0 < projected < 0.0 and across < 1.8):
                        car_s = projected
                        tangent = start_heading
                    else:
                        continue
                angle = math.radians(float(car.get('angle', 0.0)))
                velocity_dir = (math.sin(angle), math.cos(angle))
                alignment = _dot(velocity_dir, tangent)
                if alignment < 0.55:
                    # Azonos lane azonosítónál a SUMO iránya átmenetileg hibás
                    # lehet; ilyenkor még nem tekintjük szabadnak a célsávot.
                    if same_lane and abs(car_s-ego_s) < 35.0:
                        return False, f'iranybizonytalan jarmu: {car.get("id")}'
                    continue
                speed_along = speed_ms * max(0.0, alignment)
                gap = car_s - ego_s
                if gap < 0.0:
                    need = max(MERGE_REAR_MIN_M,
                               speed_along*MERGE_REAR_HEADWAY_S +
                               max(0.0, speed_along-ego_ms)*horizon + MERGE_EXTRA_M)
                    if -gap < need:
                        ttc = (-gap)/max(speed_along-ego_ms, 0.05)
                        return False, (f'hatulrol kozeledo {car.get("id")} '
                                       f'({-gap:.0f} m, {speed_ms*3.6:.0f} km/h, '
                                       f'felzarkozas ~{ttc:.1f} s)')
                else:
                    need = max(MERGE_FRONT_MIN_M,
                               ego_ms*MERGE_FRONT_HEADWAY_S +
                               max(0.0, ego_ms-speed_along)*horizon + MERGE_EXTRA_M)
                    if gap < need:
                        return False, f'cel-savban elol auto: {car.get("id")} ({gap:.0f} m)'
                # Két különböző kezdeti hosszanti pozícióból a pályák a
                # manőver végére egymás mellé érhetnek; ezt külön vizsgáljuk.
                for t in (horizon*0.4, horizon*0.7, horizon):
                    predicted = gap + (speed_along-ego_ms)*t
                    if -MERGE_REAR_MIN_M < predicted < MERGE_FRONT_MIN_M:
                        return False, (f'varhato savvaltas-konfliktus: '
                                       f'{car.get("id")} ({t:.1f} s)')
            except (ValueError, TypeError, KeyError, IndexError, OverflowError):
                return False, 'hianyos jarmuadat a SUMO pillanatkepben'
        return True, 'cel-sav szabad a teljes manoverre'

    def step(self, road_map, x, y, yaw, speed_kmh, sim_time,
             nearest_junction_distance, dt=0.05, allow_start=True):
        """Visszaadott dict: state, target (XY vagy None), speed_cap, reason.

        WAIT állapotban az eredeti sávban marad, NEM irányít a célsáv felé.
        """
        info = {'state': self.state, 'target': None, 'speed_cap': None,
                'reason': '', 'active': False, 'done': False}
        if self.state == 'IDLE':
            return info
        if road_map is None:
            self._message('SUMO savterkep nem erheto el - savvaltas tiltva', sim_time)
            info.update(state='WAIT', speed_cap=25.0, reason='nincs savterkep')
            return info

        if self.state == 'WAIT':
            junction_limit = (RIGHT_MERGE_JUNCTION_LIMIT_M if self.direction == 'RIGHT'
                              else LEFT_MERGE_JUNCTION_LIMIT_M)
            if nearest_junction_distance < junction_limit:
                self._message('Keresztezodes mar tul kozel - savvaltas elhalasztva', sim_time)
                self.reset()
                return {'state': 'CANCELLED', 'target': None, 'speed_cap': None,
                        'reason': 'keson indulo savvaltas', 'active': False, 'done': False}
            info['speed_cap'] = MERGE_MAX_KMH
            if not allow_start or speed_kmh > MERGE_START_MAX_KMH:
                info['reason'] = 'lassitas es biztonsagos inditas'
                return info
            # Az aktuális SUMO-sáv meghatározása GPS-pozíció és irányszög alapján
            nearest = road_map.nearest(x, y, yaw, max_distance=3.7)
            if nearest is None:
                self.clear_for = 0.0
                self._message('A savterkep nem talalja a BMW savjat (GPS/irany)', sim_time)
                return info
            source, dist, prog = nearest
            if self.direction == 'RIGHT':
                # Jobb oldali szomszédos célsáv ellenőrzése
                dest = road_map.by_edge.get((source.edge_id, source.index-1))
                if dest is not None:
                    _, _, src_xy, src_dir = source.project(x, y)
                    td, _, tgt_xy, tgt_dir = dest.project(x, y)
                    right_side = ((tgt_xy[0]-src_xy[0])*src_dir[1]
                                  -(tgt_xy[1]-src_xy[1])*src_dir[0])
                    alignment = _dot(src_dir, tgt_dir)
                    if (not (1.4 < right_side < 9.5) or td > 9.5
                            or alignment < 0.75):
                        dest = None
                remaining = source.length-prog
                min_remaining = RIGHT_MERGE_MIN_REMAINING_M
            else:
                # Bal oldali szomszédos célsáv ellenőrzése
                dest = road_map.by_edge.get((source.edge_id, source.index+1))
                if dest is not None:
                    _, _, src_xy, src_dir = source.project(x, y)
                    td, _, tgt_xy, tgt_dir = dest.project(x, y)
                    left_side = ((tgt_xy[1]-src_xy[1])*src_dir[0]
                                 -(tgt_xy[0]-src_xy[0])*src_dir[1])
                    alignment = _dot(src_dir, tgt_dir)
                    if (not (1.4 < left_side < 9.5) or td > 9.5
                            or alignment < 0.75):
                        dest = None
                remaining = source.length-prog
                min_remaining = LEFT_MERGE_MIN_REMAINING_M
            if dest is None or remaining < min_remaining:
                self.clear_for = 0.0
                self._message('Nincs ervenyes '+('bal' if self.direction == 'LEFT' else 'jobb')+
                              ' oldali szomszedos sav, vagy tul kozel a sav vege', sim_time)
                return info
            cars = self._read_cars(sim_time)
            clear, why = self.check_gap(cars, dest, x, y, yaw, speed_kmh,
                                        road_map=road_map)
            if not clear:
                self.clear_for = 0.0
                self._message('Varakozas: '+why, sim_time)
                info['reason'] = why
                return info
            self.clear_for += dt
            confirm_s = (RIGHT_MERGE_CONFIRM_S if self.direction == 'RIGHT'
                         else LEFT_MERGE_CONFIRM_S)
            if self.clear_for < confirm_s:
                info['reason'] = 'szabad sav ellenorzese'
                return info
            self.source, self.target = source, dest
            self.state = 'ACTIVE'
            self.start_time = sim_time
            self.target_stable = 0
            self._message(f'{self.direction} indul: {source.id} -> {dest.id}', sim_time)

        elapsed = max(0.0, sim_time-(self.start_time or sim_time))
        fraction = _ease(elapsed/MERGE_DURATION_S)
        if self.state == 'ACTIVE':
            cars = self._read_cars(sim_time)
            # Újraellenőrizzük menet közben is: korai fázisban biztonságosan
            # vissza tudunk térni a saját sávunkba, ha új autó jelent meg.
            ok, why = self.check_gap(cars, self.target, x, y, yaw, speed_kmh,
                                     horizon=max(1.0, MERGE_DURATION_S-elapsed),
                                     road_map=road_map)
            if not ok and fraction < MERGE_EARLY_ABORT_FRACTION:
                self.state = 'ABORT'
                self.abort_time = sim_time
                self.abort_from = fraction
                self._message('VISSZATERES a sajat savba: '+why, sim_time)
            elif not ok:
                self._message('FIGYELEM, uj forgalmi konfliktus savvaltas kozben: '+why, sim_time)
            d, _, _, heading = self.target.project(x, y)
            aligned = _dot(heading, (math.cos(yaw), math.sin(yaw))) > 0.76
            distance_tolerance = 1.55
            self.target_stable = self.target_stable+1 if d < distance_tolerance and aligned else 0
            if self.target_stable >= 6:
                self._message(f'Savvaltas kesz: {self.target.id}', sim_time)
                self.reset()
                return {'state':'DONE','target':None,'speed_cap':MERGE_MAX_KMH,
                        'reason':'cel-sav elerve','active':False,'done':True}

        if self.state == 'ABORT':
            elapsed_abort = max(0., sim_time-self.abort_time)
            fraction = self.abort_from*(1.0-_ease(elapsed_abort/2.0))
            d, _, _, heading = self.source.project(x, y)
            aligned = _dot(heading, (math.cos(yaw), math.sin(yaw))) > 0.86
            if elapsed_abort >= 2.0 and d < 1.0 and aligned:
                self._message('Visszateres befejezve, ujraprobalkozas kesobb', sim_time)
                self.reset()
                return {'state':'CANCELLED','target':None,'speed_cap':MERGE_MAX_KMH,
                        'reason':'visszateres befejezve','active':False,'done':False}

        # Elhúzódó átmenet esetén a célsáv geometriai követésének fenntartása
        if self.state == 'ACTIVE' and elapsed > 9.0:
            self._message('Savvaltas elhuzodik: kimeneti savterkep kovetese', sim_time)
            fraction = 1.0

        source_target, _ = road_map.lookahead(self.source, x, y, MERGE_LOOKAHEAD_M)
        dest_target, _ = road_map.lookahead(self.target, x, y, MERGE_LOOKAHEAD_M)
        waypoint = (source_target[0]*(1.0-fraction)+dest_target[0]*fraction,
                    source_target[1]*(1.0-fraction)+dest_target[1]*fraction)
        return {'state': self.state, 'target': waypoint,
                'speed_cap': MERGE_MAX_KMH, 'reason': self.state, 'active': True,
                'done': False}


def publish_video_light_status(state, sim_time, active):
    """A SUMO supervisor a Webots 3D kepen irja ki a kamera statuszat.

    Csak a megerositett jelzes lehet PIROS vagy ZOLD. Ha a kamera nem
    megbizhato, a szoveg NEM LATHATO; a kijelzes sosem engedelyez haladast.
    """
    label = state if active and state in ('RED', 'GREEN') else ('UNKNOWN' if active else 'NONE')
    record = {'state': label, 'sim_time': float(sim_time),
              'source': 'BMW_CAMERA_CONFIRMED', 'wall_time': time.time()}
    pending_path = VIDEO_LIGHT_STATUS_PATH + '.pending'
    try:
        with open(pending_path, 'w', encoding='utf-8') as file:
            json.dump(record, file, ensure_ascii=False)
        os.replace(pending_path, VIDEO_LIGHT_STATUS_PATH)
    except OSError:
        # A video overlay nem veszelyeztetheti az auto iranyitasat.
        pass


def drive_car(driver):   
    """A jármű fő vezérlő ciklusa. Inicializálja a szenzorokat és folyamatosan hívja a feldolgozó funkciókat."""
    global intersection_timer, preparing_to_stop
    global planned_decision, lane_change_command, current_lane
    
    # --- SZENZOROK BEÁLLÍTÁSA (SENSORS SETUP) ---
    has_camera = False 
    camera_width = -1
    camera_height = -1
    camera_fov = -1.0 
    camera = driver.getDevice('camera')
    if camera:  
        camera.enable(TIME_STEP)  
        has_camera = True 
        camera_width = camera.getWidth()
        camera_height = camera.getHeight()
        camera_fov = camera.getFov()

    has_cam_right = False
    cam_right_width, cam_right_height = 0, 0
    cam_right = driver.getDevice('camera_right') # Táblafelismerő kamera
    if cam_right:
        cam_right.enable(TIME_STEP)
        if cam_right.hasRecognition(): cam_right.recognitionEnable(TIME_STEP)
        has_cam_right = True
        cam_right_width, cam_right_height = cam_right.getWidth(), cam_right.getHeight()

    has_cam_light = False
    cam_light_width, cam_light_height = 0, 0
    cam_light = driver.getDevice('camera_light') # Közlekedési lámpa kamera
    if cam_light:
        cam_light.enable(TIME_STEP)
        has_cam_light = True
        cam_light_width, cam_light_height = cam_light.getWidth(), cam_light.getHeight()

    # ELSŐ LIDAR (Távolságmérő akadályokhoz)
    sick_width, sick_range, sick_fov = -1, -1.0, -1.0 
    global obstacle_dist
    obstacle_angle = 0.0  
    enable_collision_avoidance = False 
    lidar = driver.getDevice('Sick LMS 291')
    if lidar:
        lidar.enable(TIME_STEP)
        enable_collision_avoidance = True
        sick_width, sick_range, sick_fov = lidar.getHorizontalResolution(), lidar.getMaxRange(), lidar.getFov()

    # HÁTSÓ LIDAR
    sick_back_width, sick_back_fov, sick_back_data = -1, -1.0, None
    lidar_back = driver.getDevice('lidar_back')
    if lidar_back:
        lidar_back.enable(TIME_STEP)
        sick_back_width, sick_back_fov = lidar_back.getHorizontalResolution(), lidar_back.getFov()
        print("Hatso lidar csatlakoztatva.")
    
    # KIJELZŐK (DISPLAYS) Inicializálása
    enable_display = False 
    display = driver.getDevice('display')
    if display:
        speedometer_image = display.imageLoad('speedometer.png')
        enable_display = True 

    display_front = driver.getDevice('radar_display_front')
    display_back = driver.getDevice('radar_display_back')
    
    # GPS és inerciális egység (IU) a pozicionáláshoz
    has_gps = False 
    gps = driver.getDevice('gps')
    if gps:
        gps.enable(TIME_STEP)
        has_gps = True 
        
    has_iu = False
    iu = driver.getDevice('inertial_unit')
    if iu:
        iu.enable(TIME_STEP)
        has_iu = True

    keyboard = driver.getKeyboard()
    keyboard.enable(TIME_STEP)   
    
    global PID_need_reset
    global steering_angle
    wheel_angle = 0.0
    manual_steering = 0
    autodrive = True
    
    last_light_status = None
    stopped_at_red = False
    light_tracker = LightStateTracker()
    print('[LAMPA] Fazisadat-fajl:', LIGHT_STATE_PATH, flush=True)
    light_warning_printed = False
    light_cap = None
    light_approach = None
    right_turn_phase = None
    right_turn_started_at = None
    left_turn_phase = None
    left_turn_incoming = None
    left_turn_started_at = None
    left_turn_entry_m = 0.0
    left_exit_lane = None
    left_exit_stable_frames = 0
    right_turn_incoming = None
    right_turn_entry_m = LIGHT_RIGHT_TURN_ENTRY_M
    right_exit_lane = None
    exit_lane_stable_frames = 0
    lane_safety = SafeLaneChange(PRIORITY_SNAPSHOT_PATH)
    lane_change_disabled_intersections = set()
    try:
        road_map = RoadLaneMap(default_network_path(__file__))
        print(f'[SAV TERKEP] {len(road_map.lanes)} sav betoltve')
    except Exception as exc:
        road_map = None
        print(f'[SAV TERKEP] Hiba: {exc}. Lampas jobbra kanyar biztonsagi leallasra valt.')
    light_tracked_box = None
    light_box_last_seen = -1e9
    light_last_camera_positive_time = -1e9
    light_last_camera_raw = None
    light_crossing_authorized = False
    light_source = None
    last_brake_reason = None
    lidar_green_danger_frames = 0
    lidar_maneuver_danger_frames = 0
    lidar_maneuver_until = -1e9
    
    TARGET_X = 0.0
    TARGET_Y = 0.0
    is_navigating_to_waypoint = False 
    last_intersection_id = None
    
    # Kezdeti jármű beállítások
    if (has_camera): set_speed(driver, 50.0)
    driver.setHazardFlashers(True)
    driver.setDippedBeams(True)
    driver.setAntifogLights(True)
    driver.setWiperMode(driver.SLOW)    
 
    print_help()  
    smooth_speed = 0.0
    yolo_counter = 0
    priority_control = JunctionPriorityController()
    priority_info = {"junction_id": None, "allow_turn": True, "speed_cap": None, "hold_brake": False}
    i = 0 
  
    # Mérési adatgyűjtő példányosítása (reprodukáláshoz engedélyezhető)
    # evaluator = SimulationEvaluator(
    #     seed=TEST_SEED,
    #     lidar_stop_m=LIDAR_STOP_THRESHOLD_M,
    #     scenario=TEST_SCENARIO,
    #     max_sim_time_s=TEST_MAX_SIM_S,
    #     priority_snapshot_path=PRIORITY_SNAPSHOT_PATH,
    #     stop_junction_pos=PRIORITY_JUNCTIONS['Second_Normal'],
    #     stop_center_offset_m=STOP_CENTER_OFFSET_M,
    # )
    
    # FŐ SZIMULÁCIÓS CIKLUS (Main loop)
    while driver.step() != -1:
        yolo_counter += 1
        check_keyboard(driver, keyboard, autodrive, has_camera, manual_steering)
        
        # A vezérlési logika a megadott TIME_STEP időközönként fut le
        if (i % int(TIME_STEP / driver.getBasicTimeStep()) == 0): 
            camera_image = None
            sick_data, sick_back_data = None, None 
            img_right, img_light = None, None
            
            # Képek és szenzoradatok beolvasása az aktuális frame-en
            if has_camera: camera_image = camera.getImage() 
            if enable_collision_avoidance: sick_data = lidar.getRangeImage()
            if lidar_back: sick_back_data = lidar_back.getRangeImage() 
            if has_cam_right: img_right = cam_right.getImage()
            if has_cam_light: img_light = cam_light.getImage()

            # --- POZÍCIÓ ÉS KERESZTEZŐDÉS FIGYELÉS ---
            current_x, current_y, current_yaw = 0.0, 0.0, 0.0
            if has_gps and has_iu:
                coords = gps.getValues()
                current_x = coords[0]
                current_y = coords[1]
                current_yaw = iu.getRollPitchYaw()[2] # Jármű aktuális irányszöge
                # Kanyarodási irány előzetes kisorsolása az elsőbbségi vizsgálathoz
                if planned_decision is None:
                    for inter0 in INTERSECTIONS:
                        distance0 = math.hypot(current_x-inter0['pos'][0],
                                               current_y-inter0['pos'][1])
                        if (14.0 <= distance0 < 70.0 and
                                last_intersection_id != inter0['id']):
                            planned_decision = random.choice(['STRAIGHT', 'LEFT', 'RIGHT'])
                            print(f"[KOZELEDUNK: {inter0['id']}] Irany: {planned_decision}")
                            break
                # Tavolabbi piros targyak soha nem allithatjak meg a BMW-t.
                light_approach = get_light_approach(current_x, current_y, current_yaw)
                priority_info = priority_control.update(
                    current_x, current_y, current_yaw,
                    driver.getCurrentSpeed(), planned_decision, TIME_STEP / 1000.0,
                    sim_time=driver.getTime()
                )
                
                
                # Távolságmérés az összes ismert kereszteződéshez
                for inter in INTERSECTIONS:
                    dist = math.sqrt((current_x - inter["pos"][0])**2 + (current_y - inter["pos"][1])**2)
                    
                    # 1. ELŐZETES DÖNTÉS ÉS SÁVVÁLTÁS INDÍTÁSA (45 méterre a kereszteződéstől)
                    if dist < 70.0 and dist >= 14.0 and last_intersection_id != inter["id"]:
                        
                        # A) Ha még nincs döntés, sorsolunk EGYETLEN EGYSZER egy haladási irányt
                        if planned_decision is None:
                            planned_decision = random.choice(["STRAIGHT", "LEFT", "RIGHT"])
                            print(f"\n[KÖZELEDÜNK: {inter['id']}] Távolság: {dist:.1f}m | Tervezett irány: {planned_decision}")
                        
                        # B) Szükség esetén sávváltási kérelem indítása a biztonsági állapotgépen keresztül
                        if inter['id'] not in lane_change_disabled_intersections:
                            if planned_decision == 'RIGHT' and current_lane == 'INNER':
                                lane_safety.request('RIGHT')
                            elif planned_decision == 'LEFT' and current_lane == 'OUTER':
                                lane_safety.request('LEFT')
                            
                    # 2. A sávváltás befejezését a SUMO sávgeometriája méri,
                    # nem a kamera egyetlen frame-ben becsült INNER/OUTER értéke.
                    if dist > 85.0:
                        lane_change_disabled_intersections.discard(inter['id'])

                    # 3. KERESZTEZŐDÉS ELÉRÉSE ÉS KANYARODÁS (12 méteren belül)
                    # Lampas jobbkanyar eseten meg a STOP-vonal elott tervezzuk
                    # meg az ivet; 14m-es sugar mellett a kulso savban mar
                    # fizikailag tul keso lehet az oszlop elkerulese.
                    light_right_early = (inter["type"] == "light" and
                                         planned_decision == "RIGHT" and
                                         current_lane == "OUTER" and dist < 25.0)
                    if ((dist < 14.0 or light_right_early) and
                            last_intersection_id != inter["id"] and
                            not (priority_info["junction_id"] == inter["id"] and not priority_info["allow_turn"])):
                        
                        lane_change_command = None # Nyers képi sávváltás tiltva
                        lane_safety.cancel_pending()
                        
                        if planned_decision is None:
                            planned_decision = "STRAIGHT"
                            
                        # Hibakezelés: Ha nem sikerült átsorolni, haladjunk biztonságosan egyenesen
                        actual_lane = current_lane
                        if road_map is not None:
                            nearby_lane = road_map.nearest(current_x, current_y,
                                                           current_yaw, max_distance=2.1)
                            if nearby_lane is not None:
                                actual_lane = 'OUTER' if nearby_lane[0].index == 0 else 'INNER'
                        if lane_safety.state in ('ACTIVE', 'ABORT'):
                            print('[SAVVALTAS] Manover meg folyamatban a keresztezodesnel; egyenesen haladunk!')
                            decision = 'STRAIGHT'
                        elif planned_decision == "RIGHT" and actual_lane == "INNER":
                            print("[HIBA] Nem sikerült átsorolni! Biztonsági okból EGYENESEN haladunk tovább.")
                            decision = "STRAIGHT"
                        elif planned_decision == "LEFT" and actual_lane == "OUTER":
                            print("[HIBA] Nem sikerült átsorolni! Biztonsági okból EGYENESEN haladunk tovább.")
                            decision = "STRAIGHT"
                        else:
                            decision = planned_decision

                        print(f"[KERESZTEZŐDÉS ÉSZLELVE: {inter['id']}] Végleges irány: {decision}")

                        # Célkoordináták generálása a Pure Pursuit algoritmushoz a kanyarodáshoz
                        if decision == "LEFT":
                            # 3 fazis: beerkezes a keresztezodes kozepeig,
                            # balra iv, majd kimeneti SUMO savkovetes.
                            center = inter['pos']
                            entry = _priority_classify(current_x-center[0],
                                                       current_y-center[1])
                            left_turn_incoming = _priority_incoming_direction(entry)
                            left_exit_lane = left_turn_exit_lane(
                                road_map, center, left_turn_incoming)
                            left_exit_stable_frames = 0
                            radius = 2.93 / math.tan(abs(LEFT_TURN_STEER_RAD))
                            left_turn_entry_m = max(2.0, radius - (
                                LEFT_TURN_INNER_LANE_CENTER_M + LEFT_TURN_LANE_RIGHT_BIAS_M))
                            if left_exit_lane is None:
                                left_turn_phase = 'BLOCKED'
                                print('[BALRA] Nincs megfelelo kimeneti SUMO sav! Biztonsagi megallas.')
                            else:
                                left_turn_phase = 'FORWARD'
                                print(f'[BALRA] Cel sav={left_exit_lane.id}; '
                                      f'ivkezdet={left_turn_entry_m:.1f}m; '
                                      f'sarga vonal elkerules bias={LEFT_TURN_LANE_RIGHT_BIAS_M:.2f}m')
                            is_navigating_to_waypoint = True
                        elif decision == "RIGHT":
                            if inter["type"] == "light":
                                # Háromfázisú, lámpaoszlop-kikerülő jobbra kanyarodás inicializálása
                                cx, cy = LIGHT_CENTER
                                entry = _priority_classify(current_x-cx, current_y-cy)
                                right_turn_incoming = _priority_incoming_direction(entry)
                                right_turn_entry_m, pole_margin = choose_right_turn_entry(
                                    current_x, current_y, LIGHT_CENTER, right_turn_incoming)
                                right_exit_lane = (road_map.exit_lane(LIGHT_CENTER, right_turn_incoming)
                                                   if road_map is not None else None)
                                exit_lane_stable_frames = 0
                                if right_turn_entry_m is None or right_exit_lane is None:
                                    right_turn_phase = 'BLOCKED'
                                    print('[JOBBRA] Nincs ellenorzott oszlopkerulo iv vagy kimeneti sav! Megallas.')
                                else:
                                    right_turn_phase = 'FORWARD'
                                    print(f'[JOBBRA] Oszlopkerules: ivkezdet={right_turn_entry_m:.1f} m; '
                                          f'jarmutest-oszlop tavolsag={pole_margin:.2f} m; '
                                          f'kimeneti sav={right_exit_lane.id}')
                                right_turn_started_at = driver.getTime()
                            else:
                                D, W = 8.0, 8.0
                                TARGET_X = current_x + D * math.cos(current_yaw) + W * math.sin(current_yaw)
                                TARGET_Y = current_y + D * math.sin(current_yaw) - W * math.cos(current_yaw)
                                right_turn_phase = None
                            is_navigating_to_waypoint = True
                        else:
                            # EGYENES HALADÁS JAVÍTÁSA: 
                            # Célpont 35 méterre előre, hogy a teljes kereszteződésen stabilan átvigye
                            D = 35.0
                            
                            # Opcionális stabilizátor: Ha a város útjai tökéletesen 90 fokos rácsban vannak, 
                            # ez a sor a legközelebbi egyenes irányra (É/D/K/Ny) pattintja az autót, kizárva a rángatást.
                            ideal_yaw = round(current_yaw / (math.pi/2)) * (math.pi/2)
                            
                            TARGET_X = current_x + D * math.cos(ideal_yaw)
                            TARGET_Y = current_y + D * math.sin(ideal_yaw)
                            is_navigating_to_waypoint = True

                        last_intersection_id = inter["id"]
                        planned_decision = None

            # --- KÉPFELDOLGOZÁS VÉGREHAJTÁSA ---
            if has_cam_right:
                # Dinamikus mintavételezés: megállásra felkészüléskor sűrűbb táblakeresés
                yolo_interval = 4 if preparing_to_stop else 8
                if yolo_counter % yolo_interval == 0:
                    process_signs(cam_right_width, cam_right_height, img_right,
                                  priority_control=priority_control,
                                  ego_pose=(current_x, current_y, current_yaw) if has_gps and has_iu else None,
                                  sim_time=driver.getTime())
                
            # A kozvetlen LED-fazis elsodleges, a kamera pirosat
            # jelezhet. Ismeretlen fazis nem enged indulast.
            light_status = None
            light_pixel_count = 0
            phase_state = None
            if light_approach is None:
                # Elhagytuk a lampas keresztezodes kornyeket.
                light_tracker.reset()
                light_tracked_box = None
                light_last_camera_positive_time = -1e9
                light_last_camera_raw = None
                light_crossing_authorized = False
                last_light_status = None
                light_warning_printed = False
                light_source = None
            else:
                raw_state = None
                sampled = False
                if has_cam_light:
                    if yolo_counter % LIGHT_CHECK_EVERY_N_TICKS == 0:
                        sampled = True
                        old_box = light_tracked_box if (driver.getCurrentSpeed() < 3.5 and
                            driver.getTime()-light_box_last_seen < 6.0) else None
                        raw_state, light_pixel_count, found_box = process_traffic_lights(
                            cam_light_width, cam_light_height, img_light, previous_box=old_box)
                        if found_box is not None:
                            light_tracked_box = found_box
                            light_box_last_seen = driver.getTime()
                    elif (light_tracked_box is not None and img_light is not None and
                          driver.getCurrentSpeed() < 3.5 and
                          driver.getTime()-light_box_last_seen < 6.0):
                        sampled = True
                        frame = np.frombuffer(img_light, dtype=np.uint8).reshape(
                            cam_light_height, cam_light_width, 4)
                        x1, y1, x2, y2 = light_tracked_box
                        raw_state, light_pixel_count = _read_lamp_color(
                            frame[y1:y2, x1:x2, :3])
                    if sampled:
                        light_tracker.observe(raw_state)
                        if raw_state in ('GREEN', 'RED'):
                            light_last_camera_positive_time = driver.getTime()
                        # Ha a kovetkezo megfigyeles masik szint vagy semmit
                        # jelez, a korabbi zold nem jogosithat tovabbhaladasra.
                        light_last_camera_raw = raw_state

                phase_state = read_real_traffic_light_state(
                    driver.getTime(), current_x, current_y)
                if phase_state is not None:
                    # A valos lampafazis erosebb a kep alapjan kovetett,
                    # akar elotterbe kerulo masik lampafejnel.
                    light_status = phase_state
                    light_source = 'LED_FAZIS'
                elif (light_tracker.confirmed == 'RED' and
                      light_last_camera_raw == 'RED' and
                      driver.getTime()-light_last_camera_positive_time <= LIGHT_CAMERA_MAX_AGE_S):
                    # A kamera felismerhet egy masik iranyhoz tartozo zold lampat.
                    # Ha a valodi LED-fazis nem erheto el, a kameratol csak
                    # a piros figyelmeztetest fogadjuk el, indulast nem.
                    light_status = 'RED'
                    light_source = 'KAMERA_PIROS'
                else:
                    # BIZTONSAG: None / regebbi zold nem zold.
                    light_status = 'UNKNOWN'
                    light_source = 'NINCS_FRISS_FAZIS'

                # Csak igazolt zoldnel, a stopvonal tenyleges eleresekor
                # engedjuk a keresztezodes mar megkezdett atszeleset.
                if light_status == 'GREEN' and light_approach[1] <= -0.30:
                    # Csak a stopvonal valos atlepesekor latjuk megkezdettnek.
                    light_crossing_authorized = True

            # 5 Hz frissites: video-HUD statusza MEGEGYEZIK a vezeto
            # altal hasznalt (megerositett) lampajelzessel.
            if yolo_counter % 4 == 0:
                publish_video_light_status(light_status, driver.getTime(),
                                           light_approach is not None)

            if autodrive and has_camera:
                if light_status != last_light_status:
                    if light_status in ('RED','RED_YELLOW','YELLOW','UNKNOWN'):
                        print(f'[LAMPA] MEGALLAS/VARAKOZAS: {light_status}, forras={light_source}')
                    elif light_status == 'GREEN':
                        print(f'[LAMPA] Igazolt ZOLD, forras={light_source} - indulhat')
                    last_light_status = light_status

                # --- CÉLSEBESSÉG LOGIKA (TARGET SPEED LOGIC) ---
                global active_speed_limit, strong_curve_timer
                
                target_speed = active_speed_limit 
                braking_now = False
                obstacle_angle = UNKNOWN
                obstacle_dist = 0.0
                lidar_brake_applied = False
                lidar_soft_cap = None  # STOP/PIROS miatti normal ciklus kihagyasakor is definialt
                lane_change_plan = None
                
                # 1. Erős kanyar tábla logika
                if strong_curve_timer > 0:
                    #target_speed = min(target_speed, 30.0) 
                    strong_curve_timer -= 1

                # 3. Jelzőlámpás megállás (piros, sárga, piros-sárga vagy ismeretlen fázis esetén)
                light_cap = None
                must_stop_at_light = (light_approach is not None and
                    not light_crossing_authorized and light_status != 'GREEN')
                if must_stop_at_light:
                    _, distance_to_line = light_approach
                    light_cap = light_approach_speed_cap(distance_to_line)
                    if light_cap <= 0.0:
                        braking_now = True
                    target_speed = min(target_speed, light_cap)
                    stopped_at_red = True

                # --- INDULÁS ÉS ADAPTÍV SEBESSÉGSZABÁLYOZÁS ---
                if not braking_now:     
                    if stopped_at_red and light_status == 'GREEN':
                        print('LÁMPA: ZOLD -> INDULAS!')
                        stopped_at_red = False
                        intersection_timer = 80
                    elif light_approach is None:
                        stopped_at_red = False
                        
                    # KÉSZÜLŐDÉS A MEGÁLLÁSRA (Távoli tábla észlelve, finom lassítás)
                    if preparing_to_stop and intersection_timer == 0:
                        target_speed = min(target_speed, 20.0) 
                    
                    # Sávváltás: előbb várjuk meg, hogy a hátulról gyorsabban
                    # érkező autó is ELHALADJON. A várakozás közben a BMW
                    # továbbra is a SAJÁT sávjában tartja a kormányt.
                    if has_gps and has_iu and not is_navigating_to_waypoint:
                        junction_distance = min(math.hypot(current_x-it['pos'][0],
                                                           current_y-it['pos'][1])
                                                for it in INTERSECTIONS)
                        lane_change_plan = lane_safety.step(
                            road_map, current_x, current_y, current_yaw,
                            driver.getCurrentSpeed(), driver.getTime(),
                            junction_distance, TIME_STEP/1000.0,
                            allow_start=((light_approach is None or light_status == 'GREEN') and
                                         not priority_info.get('hold_brake', False)))
                        if lane_change_plan['state'] in ('CANCELLED', 'DONE'):
                            nearest_inter = min(INTERSECTIONS,
                                key=lambda it: math.hypot(current_x-it['pos'][0],
                                                          current_y-it['pos'][1]))
                            lane_change_disabled_intersections.add(nearest_inter['id'])
                            if lane_change_plan['state'] == 'DONE':
                                # Az aktualis sávot a SUMO geometria igazolta.
                                # A kamera INNER/OUTER azonnali becslése keshet.
                                if planned_decision == 'RIGHT':
                                    current_lane = 'OUTER'
                                elif planned_decision == 'LEFT':
                                    current_lane = 'INNER'
                        if lane_change_plan['speed_cap'] is not None:
                            target_speed = min(target_speed, lane_change_plan['speed_cap'])
                    # A LiDAR a pillanatnyi NEM hitelesített sávváltási
                    # parancs miatt többé nem jósol hosszú ívet a korlátba.
                    lidar_steer = steering_angle
                    if lane_change_plan and lane_change_plan['active']:
                        if lane_safety.state == 'ACTIVE' and lane_safety.direction in ('RIGHT', 'LEFT'):
                            # Mindket iranyban a kamerás PID kormanyoz, ne a
                            # terkeppel elorevetitett tavoli ivet lassuk LiDAR-palynak.
                            lidar_steer = steering_angle
                        else:
                            lidar_steer, _, _ = calculate_pure_pursuit(
                                current_x, current_y, current_yaw,
                                *lane_change_plan['target'])
                    elif lane_safety.state == 'WAIT':
                        lidar_steer = 0.0
                    # Jobbra savvaltasnal es jobbkanyarban a korlat szeli
                    # pontjaihoz nem toljuk a jarmu palyajat 9 meteren at.
                    right_merging = bool(
                        (lane_change_plan and lane_change_plan['active'] and
                         lane_safety.direction == 'RIGHT') or
                        (right_turn_phase in ('FORWARD','ARC','EXIT')))
                    if right_merging:
                        lidar_maneuver_until = driver.getTime() + 2.5
                    right_maneuver_lidar = (right_merging or
                                            driver.getTime() < lidar_maneuver_until)
                    # Lidar akadályvizsgálat
                    if enable_collision_avoidance:
                        obstacle_angle = process_lidar_data(
                            sick_width, sick_range, sick_fov, sick_data,
                            planned_steer=lidar_steer,
                            lane_change_active=right_maneuver_lidar or bool(
                                lane_change_plan and lane_change_plan['active']))
                    else:
                        obstacle_angle = UNKNOWN
                        obstacle_dist = 0.0
   
                    # A teljes LiDAR STOP kuszobe 3 meter minden uzemmodban.
                    # Nagyobb tavolsagrol csak fokozatos lassitas. Igy 4-6 m-re
                    # levo tabla / korlat nem allitja meg folyamatosan a BMW-t.
                    # Az akadalyklaszter- es korlatszures tovabbra is
                    # hasznaljuk, hogy tenyleg az elozo savobjektum szamitson.
                    green_junction = (light_status == 'GREEN' and light_approach is not None)
                    if green_junction:
                        target_speed = min(target_speed, LIDAR_GREEN_INTERSECTION_MAX_KMH)
                    lidar_soft_cap = None
                    if enable_collision_avoidance and obstacle_angle != UNKNOWN and obstacle_dist < 20.0:
                        lidar_soft_cap = lidar_three_meter_speed_cap(obstacle_dist)
                        if obstacle_dist <= LIDAR_STOP_THRESHOLD_M:
                            target_speed = 0.0
                            lidar_brake_applied = True
                        else:
                            target_speed = min(target_speed, lidar_soft_cap)
                    else:
                        lidar_green_danger_frames = 0
                        lidar_maneuver_danger_frames = 0

                    # =========================================================
                    # --- IRÁNYÍTÁS VÁLASZTÓ (PURE PURSUIT VAGY PID) ---
                    # =========================================================
                    
                    if has_gps and has_iu and is_navigating_to_waypoint:
                        # Lampas jobb kanyar: 3 fazis, explicit folyamatos
                        # elorehaladas -> koriv -> jobb oldali kijarati sav.
                        if left_turn_phase == 'BLOCKED':
                            target_speed = 0.0
                            wheel_angle = set_steering_angle(driver, 0.0)
                            PID_need_reset = True

                        elif left_turn_phase == 'FORWARD' and left_turn_incoming is not None:
                            center = INTERSECTIONS[0]['pos'] if last_intersection_id == INTERSECTIONS[0]['id'] else INTERSECTIONS[1]['pos']
                            remaining = right_turn_entry_distance(
                                current_x, current_y, center, left_turn_incoming)
                            target_speed = min(target_speed, LEFT_TURN_MAX_KMH)
                            if remaining > left_turn_entry_m:
                                target_yaw = math.atan2(left_turn_incoming[1], left_turn_incoming[0])
                                heading_error = _norm_angle(current_yaw-target_yaw)
                                wheel_angle = set_steering_angle(
                                    driver, max(-0.15, min(0.15, heading_error*0.85)))
                            else:
                                left_turn_phase = 'ARC'
                                left_turn_started_at = driver.getTime()
                                wheel_angle = set_steering_angle(driver, LEFT_TURN_STEER_RAD)
                                print('[BALRA] Iv megkezdve; kimeneti sav kovetese elokeszitve')
                            PID_need_reset = True

                        elif left_turn_phase == 'ARC' and left_turn_incoming is not None:
                            incoming_yaw = math.atan2(left_turn_incoming[1], left_turn_incoming[0])
                            turned_left = _norm_angle(current_yaw-incoming_yaw)
                            target_speed = min(target_speed, LEFT_TURN_MAX_KMH)
                            wheel_angle = set_steering_angle(driver, LEFT_TURN_STEER_RAD)
                            PID_need_reset = True
                            if driver.getTime()-left_turn_started_at > 15.0:
                                left_turn_phase = 'BLOCKED'
                                target_speed = 0.0
                                print('[BALRA] Iv nem fejezodott be 15s alatt; megallas')
                            elif turned_left >= math.radians(LEFT_TURN_HEADING_DEG):
                                left_turn_phase = 'EXIT'
                                print(f'[BALRA] Iv befejezve ({math.degrees(turned_left):.0f} fok); '
                                      f'SUMO sav: {left_exit_lane.id if left_exit_lane else "NINCS"}')

                        elif left_turn_phase == 'EXIT':
                            target_speed = min(target_speed, LEFT_TURN_MAX_KMH)
                            if left_exit_lane is None or road_map is None:
                                left_turn_phase = 'BLOCKED'
                                target_speed = 0.0
                                print('[BALRA] Kimeneti sav elerhetetlen, megallas')
                            else:
                                path_error, progress, _, heading = left_exit_lane.project(
                                    current_x, current_y)
                                target = left_turn_exit_target(
                                    road_map, left_exit_lane, current_x, current_y)
                                steer, _, _ = calculate_pure_pursuit(
                                    current_x, current_y, current_yaw, *target)
                                wheel_angle = set_steering_angle(driver, steer)
                                PID_need_reset = True
                                aligned = (math.cos(current_yaw)*heading[0] +
                                           math.sin(current_yaw)*heading[1])
                                if path_error < 1.2 and aligned > 0.92:
                                    left_exit_stable_frames += 1
                                else:
                                    left_exit_stable_frames = 0
                                if left_exit_stable_frames >= LEFT_TURN_EXIT_STABLE_FRAMES:
                                    is_navigating_to_waypoint = False
                                    left_turn_phase = None
                                    left_turn_incoming = None
                                    left_exit_lane = None
                                    PID_need_reset = True
                                    print('[BALRA] Savkozep elerve, PID savtartas visszaadva')
                                elif path_error > LEFT_TURN_MAP_MAX_ERROR_M:
                                    left_turn_phase = 'BLOCKED'
                                    target_speed = 0.0
                                    print(f'[BALRA] Savtol tavolsag {path_error:.1f}m; biztonsagi megallas')

                        elif right_turn_phase == 'BLOCKED':
                            target_speed = 0.0
                            wheel_angle = set_steering_angle(driver, 0.0)
                            PID_need_reset = True
                        elif right_turn_phase == 'FORWARD' and right_turn_incoming is not None:
                            remaining = right_turn_entry_distance(current_x, current_y,
                                                                  LIGHT_CENTER, right_turn_incoming)
                            target_speed = min(target_speed, LIGHT_RIGHT_TURN_MAX_KMH)
                            if remaining > right_turn_entry_m:
                                # Az eredeti iranyt tartjuk, nem egy oldalra eso
                                # tavoli waypoint felé rantjuk a kormanyt.
                                aim_yaw = math.atan2(right_turn_incoming[1], right_turn_incoming[0])
                                heading_error = _norm_angle(current_yaw-aim_yaw)
                                wheel_angle = set_steering_angle(driver, max(-.15, min(.15, heading_error*.85)))
                            else:
                                right_turn_phase = 'ARC'
                                right_turn_started_at = driver.getTime()
                                print(f'[JOBBRA] Lampapont elhagyva; iv indul: kozponttavolsag {remaining:.1f} m')
                                wheel_angle = set_steering_angle(driver, LIGHT_RIGHT_TURN_STEER_RAD)
                            PID_need_reset = True

                        elif right_turn_phase == 'ARC' and right_turn_incoming is not None:
                            aim_yaw = math.atan2(right_turn_incoming[1], right_turn_incoming[0])
                            turned_right = _norm_angle(aim_yaw-current_yaw)
                            target_speed = min(target_speed, LIGHT_RIGHT_TURN_MAX_KMH)
                            wheel_angle = set_steering_angle(driver, LIGHT_RIGHT_TURN_STEER_RAD)
                            PID_need_reset = True
                            if driver.getTime() - right_turn_started_at > 15.0:
                                right_turn_phase = 'BLOCKED'
                                target_speed = 0.0
                                print('[JOBBRA] Biztonsagi leallas: 15s alatt nem sikerult elfordulni.')
                            if right_turn_phase == 'ARC' and turned_right >= math.radians(LIGHT_RIGHT_TURN_HEADING_DEG):
                                # Nincs fix, 32m-re mutato, a korlatba vezeto waypoint.
                                right_turn_phase = 'EXIT'
                                print(f'[JOBBRA] Iv kesz ({math.degrees(turned_right):.0f} fok); '
                                      f'SUMO kimeneti sav kovetese: {right_exit_lane.id if right_exit_lane else "NINCS"}')

                        elif right_turn_phase == 'EXIT':
                            target_speed = min(target_speed, LIGHT_RIGHT_TURN_MAX_KMH)
                            if right_exit_lane is None or road_map is None:
                                right_turn_phase = 'BLOCKED'
                                target_speed = 0.0
                                print('[JOBBRA] Kimeneti sav hianyzik, megallas!')
                            else:
                                path_error, progress, _, heading = right_exit_lane.project(current_x, current_y)
                                target, _ = road_map.lookahead(right_exit_lane, current_x, current_y, 7.0)
                                steer, _, _ = calculate_pure_pursuit(current_x, current_y,
                                                                      current_yaw, *target)
                                wheel_angle = set_steering_angle(driver, steer)
                                PID_need_reset = True
                                align = (math.cos(current_yaw)*heading[0] +
                                         math.sin(current_yaw)*heading[1])
                                if path_error < 1.3 and align > 0.91:
                                    exit_lane_stable_frames += 1
                                else:
                                    exit_lane_stable_frames = 0
                                if exit_lane_stable_frames >= 12:
                                    # Stabilan savban vagyunk: csak ekkor
                                    # adjuk vissza a vezerlest a kamera PID-nek.
                                    is_navigating_to_waypoint = False
                                    right_turn_phase = None
                                    right_turn_incoming = None
                                    right_exit_lane = None
                                    PID_need_reset = True
                                    print('[JOBBRA] Kimeneti sav elerve, savtartas visszaadva')
                                elif path_error > LIGHT_RIGHT_TURN_MAP_MAX_ERROR_M:
                                    # Tul nagy poziciohiba, nem szabad tovabb
                                    # kormanyozni vakon a korlat fele.
                                    target_speed = 0.0
                                    right_turn_phase = 'BLOCKED'
                                    print(f'[JOBBRA] Terkepelt savtol elteres: {path_error:.1f}m - megallas')

                        else:
                            # Normal bal / egyenes: eredeti Pure Pursuit.
                            steer, speed, arrived = calculate_pure_pursuit(
                                current_x, current_y, current_yaw, TARGET_X, TARGET_Y)
                            if arrived:
                                print('Celallomas elerve, visszateres a savtartasra!')
                                is_navigating_to_waypoint = False
                                right_turn_phase = None
                                right_turn_incoming = None
                                PID_need_reset = True
                            else:
                                target_speed = min(target_speed, speed)
                                if right_turn_phase is not None:
                                    target_speed = min(target_speed, LIGHT_RIGHT_TURN_MAX_KMH)
                                wheel_angle = set_steering_angle(driver, steer)
                                PID_need_reset = True
                    elif lane_change_plan and lane_change_plan['active']:
                        if (lane_safety.state == 'ACTIVE' and
                                lane_safety.direction in ('RIGHT', 'LEFT')):
                            # JOBBRA es BALRA: feher savelvalaszto vonaltol a
                            # kivant oldalra eltolt celpont, szures, majd PID.
                            # A biztonsagos cel-savot a SUMO ellenorzi ELOBB.
                            merge_direction = lane_safety.direction
                            merge_angle = filter_angle(process_camera_image(
                                camera_width, camera_height, camera_fov,
                                camera_image, merge_direction))
                            if merge_angle != UNKNOWN:
                                wheel_angle = set_steering_angle(driver, applyPID(merge_angle))
                                PID_need_reset = False
                            else:
                                # Vonalvesztesnel a SUMO savkozepponthoz
                                # vezetjuk vissza a jarmuvet, nem vakon rantunk.
                                steer, _, _ = calculate_pure_pursuit(
                                    current_x, current_y, current_yaw,
                                    *lane_change_plan['target'])
                                wheel_angle = set_steering_angle(driver, steer)
                                PID_need_reset = True
                        else:
                            # ABORT: a sajat sav fele vezeto map waypoint
                            # aktiv marad, hogy ne fejezze be rossz savban.
                            steer, _, _ = calculate_pure_pursuit(
                                current_x, current_y, current_yaw,
                                *lane_change_plan['target'])
                            wheel_angle = set_steering_angle(driver, steer)
                            PID_need_reset = True
                        target_speed = min(target_speed, lane_change_plan['speed_cap'])
                    else:
                        # Várakozó sávváltásnál a saját sávot követjük,
                        # NEM tolunk képi célpontot a korlát felé.
                        yellow_line_angle = filter_angle(process_camera_image(
                            camera_width, camera_height, camera_fov, camera_image, None))

                        if yellow_line_angle != UNKNOWN:
                            # Lassítás az egyenes sávban lévő ívek alapján
                            if abs(yellow_line_angle) > 0.15: target_speed = min(target_speed, 30.0)
                            if abs(yellow_line_angle) > 0.30: target_speed = min(target_speed, 15.0)
                    
                        if intersection_timer > 0:
                            intersection_timer -= 1
                            if intersection_timer < 60 and yellow_line_angle != UNKNOWN:
                                intersection_timer = 0
                                
                        # Irányítás átadása a P-szabályozónak, ha megtaláltuk a sávot
                        if intersection_timer > 0:
                            wheel_angle = set_steering_angle(driver, 0.0)
                            target_speed = min(target_speed, 35.0)
                            PID_need_reset = True
                        elif yellow_line_angle != UNKNOWN: 
                            wheel_angle = set_steering_angle(driver, applyPID(yellow_line_angle))
                            PID_need_reset = False
                        else:
                            # Ha elvesztettük a sávot, lassan megyünk egyenesen
                            target_speed = min(target_speed, 25.0) 
                            wheel_angle = set_steering_angle(driver, 0.0)
                            PID_need_reset = True

                # Vegso lampa-engedely. A kanyarodasi allapotgep vagy
                # az intersection_timer nem irhatja felul a megallast.
                if light_cap is not None:
                    target_speed = min(target_speed, light_cap)

                # A korlátozást sem a kanyarodás, sem a PID, sem a
                # kereszteződés utáni 35 km/h-s fix érték nem írhatja felül.
                target_speed = min(target_speed, active_speed_limit)

                # Az elsobbsegadas es a STOP mindent felulir: a PID, az ACC,
                # a keresztezodesi timer es a waypoint sem gyorsithat ilyenkor.
                if priority_info["speed_cap"] is not None:
                    target_speed = min(target_speed, priority_info["speed_cap"])
                if priority_info["hold_brake"]:
                    target_speed = 0.0
                    braking_now = True
                if priority_info["state"] == "GO":
                    preparing_to_stop = False

                # Naplozzuk az igazi fekezo okot (piros / STOP / LiDAR / ismeretlen).
                # Igy megkulonboztetheto a "zoldon all" esetben a lampatol fuggetlen ok.
                brake_reasons = []
                if light_cap is not None and light_cap <= 0.1:
                    brake_reasons.append('LAMPA_'+str(light_status))
                if priority_info.get('hold_brake', False):
                    brake_reasons.append('ELSOBBSEG')
                if right_turn_phase == 'BLOCKED':
                    brake_reasons.append('JOBBRA_BIZTONSAGI_TILATAS')
                if left_turn_phase == 'BLOCKED':
                    brake_reasons.append('BALRA_BIZTONSAGI_TILATAS')
                if lidar_brake_applied and 0.0 < obstacle_dist <= LIDAR_STOP_THRESHOLD_M:
                    brake_reasons.append(f'LIDAR_ELOTTE_{obstacle_dist:.1f}m')
                new_brake_reason = ','.join(brake_reasons) or 'EGYEB'
                if (light_status == 'GREEN' and target_speed <= 0.1 and
                        new_brake_reason != last_brake_reason):
                    print(f'[ZOLD DIAG] ok={new_brake_reason}; '
                          f'priority={priority_info.get("state")}; '
                          f'right_turn={right_turn_phase}; lidar={obstacle_dist:.1f}m')
                if target_speed <= 0.1:
                    if new_brake_reason != last_brake_reason:
                        print('[MEGALLAS OKA] ' + new_brake_reason)
                        last_brake_reason = new_brake_reason
                elif last_brake_reason is not None:
                    print('[MEGALLAS VEGE] Auto ujra indulhat')
                    last_brake_reason = None

                ## --- SEBESSÉG SIMÍTÁSA (Rángatás megelőzése) ---
                if smooth_speed < target_speed:
                    smooth_speed += 0.8  
                    if smooth_speed > target_speed: smooth_speed = target_speed
                elif smooth_speed > target_speed:
                    if target_speed == 0.0: smooth_speed -= 3.5  # Erősebb fékezés
                    else: smooth_speed -= 1.5  # Lágyabb motorfék
                    if smooth_speed < target_speed: smooth_speed = target_speed

                # --- Végső sebesség- és fékbeavatkozás ---
                if target_speed <= 0.1:
                    # STOP, piros lampa vagy kozeli LIDAR akadaly eseten is!
                    driver.setCruisingSpeed(0.0)
                    driver.setThrottle(0.0)
                    driver.setBrakeIntensity(1.0)
                    smooth_speed = 0.0
                else:
                    # Tavolsagfuggo STOP-lassitasnal a celtempo onmagaban
                    # nem mindig eleg: csuszas eseten aktivan is fekezzunk.
                    speed_error = 0.0
                    if priority_info["speed_cap"] is not None:
                        speed_error = max(0.0, driver.getCurrentSpeed() - priority_info["speed_cap"])
                    if light_cap is not None:
                        speed_error = max(speed_error, driver.getCurrentSpeed() - light_cap)
                    if lidar_soft_cap is not None:
                        speed_error = max(speed_error, driver.getCurrentSpeed() - lidar_soft_cap)
                    driver.setCruisingSpeed(max(0.0, smooth_speed))
                    driver.setBrakeIntensity(min(0.75, speed_error * 0.035))

            # Kijelzők frissítése a vizualizációhoz
            if has_gps and enable_display:
                update_speedometer(driver, display, speedometer_image, gps)
                update_radars(display_front, display_back, sick_data, sick_width, sick_fov, sick_back_data, sick_back_width, sick_back_fov) 
            # Mérési adatgyűjtés és automatikus CSV-mentés (reprodukáláshoz engedélyezhető)
            # done_eval = evaluator.step(
            #     sim_time=driver.getTime(),
            #     dt=TIME_STEP / 1000.0,
            #     x=current_x,
            #     y=current_y,
            #     yaw=current_yaw,
            #     speed_kmh=driver.getCurrentSpeed(),
            #     target_speed=target_speed,
            #     priority_info=priority_info,
            #     priority_control=priority_control,
            #     light_approach=light_approach,
            #     light_status=light_status,
            #     light_crossing_authorized=light_crossing_authorized,
            #     left_turn_phase=left_turn_phase,
            #     right_turn_phase=right_turn_phase,
            #     lane_change_plan=lane_change_plan,
            #     lane_safety=lane_safety,
            #     lidar_brake_applied=lidar_brake_applied,
            #     obstacle_dist=obstacle_dist,
            # )
            # if done_eval:
            #     driver.setCruisingSpeed(0.0)
            #     driver.setBrakeIntensity(1.0)
            #     break
        i += 1             

# Belépési pont
if __name__ == "__main__":
    driver = Driver()
    drive_car(driver)