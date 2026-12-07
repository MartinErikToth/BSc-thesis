"""Webots/SUMO city.net sávgeometria alapú segéd a BMW vezérlőhöz.

A hálózatot egyszer olvassa be; a vezetés GPS-koordinátáihoz a SUMO
netOffset értékét használja (ugyanúgy, mint a SumoSupervisor.py).
"""
import math
import os
import xml.etree.ElementTree as ET


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


def _distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


class LaneGeometry:
    def __init__(self, edge_id, index, shape):
        self.edge_id = edge_id
        self.index = index
        self.id = f'{edge_id}_{index}'
        self.shape = shape
        self.cumulative = [0.0]
        for a, b in zip(shape, shape[1:]):
            self.cumulative.append(self.cumulative[-1] + _distance(a, b))
        self.length = self.cumulative[-1]

    def at(self, progress):
        progress = max(0.0, min(self.length, progress))
        for i in range(len(self.shape)-1):
            start, end = self.cumulative[i], self.cumulative[i+1]
            if progress <= end or i == len(self.shape)-2:
                t = (progress-start)/max(end-start, 1e-9)
                a, b = self.shape[i:i+2]
                heading = ((b[0]-a[0])/max(end-start, 1e-9),
                           (b[1]-a[1])/max(end-start, 1e-9))
                return (a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1])), heading
        return self.shape[-1], (1.0, 0.0)

    def project(self, x, y):
        best = (float('inf'), 0.0, (0.0, 0.0), (1.0, 0.0))
        for i, (a, b) in enumerate(zip(self.shape, self.shape[1:])):
            dx, dy = b[0]-a[0], b[1]-a[1]
            length_squared = dx*dx+dy*dy
            if length_squared < 1e-7:
                continue
            t = max(0.0, min(1.0, ((x-a[0])*dx+(y-a[1])*dy)/length_squared))
            q = (a[0]+t*dx, a[1]+t*dy)
            d = math.hypot(x-q[0], y-q[1])
            if d < best[0]:
                length = math.sqrt(length_squared)
                best = (d, self.cumulative[i]+t*length, q,
                        (dx/length, dy/length))
        return best

    def straight_ahead(self, progress, distance=19.0, min_dot=0.974):
        if self.length-progress < distance+2.0:
            return False
        _, start_heading = self.at(progress)
        for advance in (4., 9., 14., distance):
            _, heading = self.at(progress+advance)
            if _dot(start_heading, heading) < min_dot:
                return False
        return True


class RoadLaneMap:
    def __init__(self, network_path):
        root = ET.parse(network_path).getroot()
        offset = root.find('location').get('netOffset', '0,0')
        ox, oy = map(float, offset.split(','))
        self.lanes = {}
        self.by_edge = {}
        self.successors = {}
        for edge in root.findall('edge'):
            if edge.get('function') == 'internal' or edge.get('id', '').startswith(':'):
                continue
            eid = edge.get('id')
            for node in edge.findall('lane'):
                shape_str = node.get('shape')
                if not shape_str:
                    continue
                pts = [tuple(v-c for v, c in zip(map(float, p.split(',')), (ox, oy)))
                       for p in shape_str.split()]
                if len(pts) < 2:
                    continue
                lane = LaneGeometry(eid, int(node.get('index', '0')), pts)
                self.lanes[lane.id] = lane
                self.by_edge[(eid, lane.index)] = lane
        for link in root.findall('connection'):
            src = f"{link.get('from')}_{link.get('fromLane', '0')}"
            dst = f"{link.get('to')}_{link.get('toLane', '0')}"
            if src in self.lanes and dst in self.lanes:
                self.successors.setdefault(src, []).append(dst)
        if not self.lanes:
            raise ValueError('A SUMO-hálózatban nem találtam sávokat.')

    def nearest(self, x, y, yaw, max_distance=4.0):
        heading = (math.cos(yaw), math.sin(yaw))
        best = None
        for lane in self.lanes.values():
            distance, progress, _, tangent = lane.project(x, y)
            alignment = _dot(tangent, heading)
            if distance > max_distance or alignment < 0.76:
                continue
            score = distance + (1.0-alignment)*6.0
            if best is None or score < best[0]:
                best = (score, lane, distance, progress)
        return best[1:] if best else None

    def parallel_target(self, lane, direction, x, y, yaw):
        """Csak azonos edge mentén, valóban létező és egyenes célsáv."""
        index = lane.index + (1 if direction == 'LEFT' else -1)
        target = self.by_edge.get((lane.edge_id, index))
        if target is None:
            return None
        current_proj = lane.project(x, y)
        target_proj = target.project(x, y)
        if current_proj[0] > 3.2 or target_proj[0] > 9.5:
            return None
        if not lane.straight_ahead(current_proj[1]) or not target.straight_ahead(target_proj[1]):
            return None
        if _dot(current_proj[3], target_proj[3]) < 0.97:
            return None
        if _dot(current_proj[3], (math.cos(yaw), math.sin(yaw))) < 0.90:
            return None
        return target

    def exit_lane(self, center, incoming):
        """A 90 fokkal jobbra kilépő irány helyes, jobb szélső sávja."""
        out = (incoming[1], -incoming[0])
        expected = (center[0]+out[0]*23.0, center[1]+out[1]*23.0)
        winner = None
        for lane in self.lanes.values():
            if lane.index != 0:
                continue
            d, s, _, tangent = lane.project(*expected)
            align = _dot(tangent, out)
            if d > 17.0 or align < 0.72:
                continue
            score = d + (1-align)*12.0
            if winner is None or score < winner[0]:
                winner = (score, lane)
        return winner[1] if winner else None

    def next_aligned(self, lane):
        ids = self.successors.get(lane.id, [])
        if not ids:
            return None
        _, tangent = lane.at(lane.length)
        candidates = []
        for lid in ids:
            successor = self.lanes[lid]
            _, direction = successor.at(0.0)
            aligned = _dot(tangent, direction)
            candidates.append((aligned, successor))
        aligned, target = max(candidates, key=lambda p: p[0])
        return target if aligned >= 0.5 else None

    def lookahead(self, lane, x, y, lookahead=10.0):
        """Pályapont az aktuális sávon, szükség esetén egyenes folytatáson."""
        _, progress, _, _ = lane.project(x, y)
        remaining = lookahead
        seen = set()
        while True:
            until_end = lane.length-progress
            if remaining <= until_end:
                target, _ = lane.at(progress+remaining)
                return target, lane
            nxt = self.next_aligned(lane)
            if nxt is None or nxt.id in seen:
                return lane.shape[-1], lane
            seen.add(lane.id)
            remaining -= until_end
            lane, progress = nxt, 0.0


def default_network_path(controller_file):
    project = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(controller_file))))
    return os.path.join(project, 'worlds', 'city_net', 'sumo.net.xml')
