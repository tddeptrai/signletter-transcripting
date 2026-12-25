import mediapipe as mp
from pathlib import Path
import json, os
import cv2
import numpy as np
import math

LANDMARK_PATH = Path(__file__).resolve().parent.parent / 'results' / 'landmark'
ERROR_PATH = Path(__file__).resolve().parent.parent / 'results' / 'errors'
RESULT_PATH = Path(__file__).resolve().parent.parent / 'results' / 'normalizedlandmark'


class Normaliser:
    def __init__(self):
        self.coordinates = [{'x':0,'y':0} for i in range(21)]
        self.alphabet = 'ABCDEFGHIKLMNOPQRSTUVWXY'
        self.baseVector = [0,0.25]

    @staticmethod
    def normalize_sequence_scale(landmarks, target_distance=0.25, present=None,
                                 min_distance=1e-8):
        """Scale sequence frames so wrist-to-MCP-9 distance is fixed.

        Accepts a (T, 21, 3) MediaPipe image-landmark array or one (21, 3)
        frame. Each frame is scaled isotropically about landmark 0 (the wrist),
        making the Euclidean distance from landmark 0 to 9 equal to
        ``target_distance``. The wrist coordinate is unchanged, preserving its
        image-space path and whole-hand movement. Absent, non-finite, or
        degenerate frames are left unchanged. The default target 0.25 is one
        quarter of the normalized image-coordinate scale.
        """
        points = np.asarray(landmarks, dtype=np.float64)
        single_frame = points.ndim == 2
        if single_frame:
            points = points[None, ...]
        if points.ndim != 3 or points.shape[1:] != (21, 3):
            raise ValueError(
                f"expected shape (T, 21, 3) or (21, 3), got {points.shape}"
            )
        if not np.isfinite(target_distance) or target_distance <= 0:
            raise ValueError("target_distance must be a positive finite number")
        if not np.isfinite(min_distance) or min_distance <= 0:
            raise ValueError("min_distance must be a positive finite number")

        if present is None:
            frame_present = np.ones(points.shape[0], dtype=bool)
        else:
            frame_present = np.asarray(present, dtype=bool)
            if frame_present.shape != (points.shape[0],):
                raise ValueError("present must have one value per frame")

        normalized = points.copy()
        for frame_index, frame in enumerate(points):
            if not frame_present[frame_index]:
                continue
            wrist = frame[0]
            middle_mcp = frame[9]
            if not np.isfinite(wrist).all() or not np.isfinite(middle_mcp).all():
                continue
            distance = float(np.linalg.norm(middle_mcp - wrist))
            if not np.isfinite(distance) or distance < min_distance:
                continue
            scale = float(target_distance) / distance
            normalized[frame_index] = wrist + (frame - wrist) * scale
            normalized[frame_index, 0] = wrist

        return normalized[0] if single_frame else normalized

    @staticmethod
    def wrist_mcp_plane_angles(landmarks, present=None):
        """Return sin/cos of the 0-to-9 direction in XY, XZ, and YZ planes.

        The output has shape (T, 6), ordered as sin/cos for XY, XZ, then YZ.
        Angles use the project's existing XY convention: atan2(-dx, dy).
        XZ uses atan2(-dx, dz), and YZ uses atan2(-dz, dy).
        Invalid or absent frames receive six zeros. A single (21, 3) frame
        returns shape (6,).
        """
        points = np.asarray(landmarks, dtype=np.float64)
        single_frame = points.ndim == 2
        if single_frame:
            points = points[None, ...]
        if points.ndim != 3 or points.shape[1:] != (21, 3):
            raise ValueError(
                f"expected shape (T, 21, 3) or (21, 3), got {points.shape}"
            )

        if present is None:
            frame_present = np.ones(points.shape[0], dtype=bool)
        else:
            frame_present = np.asarray(present, dtype=bool).reshape(-1)
            if frame_present.shape != (points.shape[0],):
                raise ValueError("present must have one value per frame")

        direction = points[:, 9, :] - points[:, 0, :]
        valid = frame_present & np.isfinite(direction).all(axis=1)
        output = np.zeros((points.shape[0], 6), dtype=np.float64)
        dx, dy, dz = direction[:, 0], direction[:, 1], direction[:, 2]
        angles = (
            np.arctan2(-dx, dy),  # XY: existing convention, referenced to +Y
            np.arctan2(-dx, dz),  # XZ: referenced to +Z
            np.arctan2(-dz, dy),  # YZ: referenced to +Y
        )
        for plane_index, theta_all in enumerate(angles):
            theta = theta_all[valid]
            output[valid, 2 * plane_index] = np.sin(theta)
            output[valid, 2 * plane_index + 1] = np.cos(theta)

        return output[0] if single_frame else output

    @staticmethod
    def sequence_motion_features(landmarks, timestamps_ms, present=None, reference_fps=30.0):
        """Build 30 causal movement features per frame from scaled landmarks.

        Features are: XYZ velocities of wrist and five fingertips (18), wrist
        offset from the first detected wrist (3), five flexion-angle velocities
        (5), wrapped XY/XZ/YZ orientation-angle velocities (3), and elapsed
        frame interval in nominal-frame units (1). The wrist origin uses only
        the first detected frame, so no future clip frames are needed.
        """
        points = np.asarray(landmarks, dtype=np.float64)
        if points.ndim != 3 or points.shape[1:] != (21, 3):
            raise ValueError(f"expected shape (T, 21, 3), got {points.shape}")
        timestamps = np.asarray(timestamps_ms, dtype=np.float64)
        if timestamps.shape != (points.shape[0],):
            raise ValueError("timestamps_ms must have one value per frame")
        if not np.isfinite(reference_fps) or reference_fps <= 0:
            raise ValueError("reference_fps must be a positive finite number")
        if present is None:
            frame_present = np.ones(points.shape[0], dtype=bool)
        else:
            frame_present = np.asarray(present, dtype=bool)
            if frame_present.shape != (points.shape[0],):
                raise ValueError("present must have one value per frame")

        output = np.zeros((points.shape[0], 30), dtype=np.float64)
        keypoints = (0, 4, 8, 12, 16, 20)
        finger_joints = ((1, 2, 3), (5, 6, 7), (9, 10, 11),
                         (13, 14, 15), (17, 18, 19))
        flexions = np.zeros((points.shape[0], 5), dtype=np.float64)
        orientations = np.zeros((points.shape[0], 3), dtype=np.float64)
        valid = frame_present & np.isfinite(points).all(axis=(1, 2))

        for frame_index in np.flatnonzero(valid):
            frame = points[frame_index]
            for finger_index, (a, b, c) in enumerate(finger_joints):
                first = frame[a] - frame[b]
                second = frame[c] - frame[b]
                denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
                if denominator > 1e-12:
                    cosine = float(np.dot(first, second) / denominator)
                    flexions[frame_index, finger_index] = np.pi - np.arccos(
                        np.clip(cosine, -1.0, 1.0)
                    )
            dx, dy, dz = frame[9] - frame[0]
            orientations[frame_index] = (
                np.arctan2(-dx, dy),
                np.arctan2(-dx, dz),
                np.arctan2(-dz, dy),
            )

        first_wrist = None
        for frame_index in range(points.shape[0]):
            if not valid[frame_index]:
                continue
            frame = points[frame_index]
            if first_wrist is None:
                first_wrist = frame[0].copy()
            output[frame_index, 18:21] = frame[0] - first_wrist

            if frame_index == 0:
                continue
            elapsed_seconds = (timestamps[frame_index] - timestamps[frame_index - 1]) / 1000.0
            if not np.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
                continue
            output[frame_index, 29] = elapsed_seconds * reference_fps
            if not valid[frame_index - 1]:
                continue

            previous = points[frame_index - 1]
            output[frame_index, :18] = (
                frame[list(keypoints)] - previous[list(keypoints)]
            ).reshape(-1) / elapsed_seconds
            output[frame_index, 21:26] = (
                flexions[frame_index] - flexions[frame_index - 1]
            ) / elapsed_seconds
            angle_delta = orientations[frame_index] - orientations[frame_index - 1]
            angle_delta = np.arctan2(np.sin(angle_delta), np.cos(angle_delta))
            output[frame_index, 26:29] = angle_delta / elapsed_seconds

        return output

    @staticmethod
    def normalize_landmarks(landmarks):
        """Convert 21 MediaPipe landmarks into the classifier's 65 features.

        The wrist is moved to the origin, x/y are rotated to align the
        wrist-to-middle-MCP vector, and all coordinates are scaled by its
        length. The original image-plane angle is retained as sine and cosine.
        Returns ``(feature_vector, original_angle_radians)``.
        """
        if len(landmarks) != 21:
            raise ValueError(f"expected 21 hand landmarks, got {len(landmarks)}")

        points = np.asarray(
            [(point.x, point.y, point.z) for point in landmarks],
            dtype=np.float64,
        )
        points -= points[0]

        direction_x, direction_y = points[9, 0], points[9, 1]
        scale = math.hypot(direction_x, direction_y)
        if scale < 1e-8:
            raise ValueError("wrist and middle-finger MCP are too close to normalize")

        original_angle = math.atan2(-direction_x, direction_y)
        rotation = -original_angle
        cosine, sine = math.cos(rotation), math.sin(rotation)
        x = points[:, 0].copy()
        y = points[:, 1].copy()
        points[:, 0] = x * cosine - y * sine
        points[:, 1] = x * sine + y * cosine
        points /= scale

        angle_features = np.asarray(
            [math.sin(original_angle), math.cos(original_angle)],
            dtype=np.float64,
        )
        features = np.concatenate((points.reshape(-1), angle_features))
        return features, original_angle

    @staticmethod
    def normalize_3d_landmarks(landmarks):
        """Return 65 features with the MCP axis on +Y and palm normal on -Z.

        The wrist is moved to the origin, the wrist-to-middle-MCP vector is
        rotated onto +Y, and the palm normal is rotated toward camera-facing
        -Z. Coordinates are scaled by the wrist-to-middle-MCP 3D distance.
        The original image-plane angle is retained as sine and cosine.
        Returns ``(feature_vector, original_angle_radians)``.
        """
        if len(landmarks) != 21:
            raise ValueError(f"expected 21 hand landmarks, got {len(landmarks)}")

        points = np.asarray(
            [(point.x, point.y, point.z) for point in landmarks],
            dtype=np.float64,
        )
        points -= points[0]

        direction_x, direction_y = points[9, 0], points[9, 1]
        scale = float(np.linalg.norm(points[9]))
        if scale < 1e-8:
            raise ValueError("wrist and middle-finger MCP are too close to normalize")

        original_angle = math.atan2(-direction_x, direction_y)
        rotation = -original_angle
        cosine, sine = math.cos(rotation), math.sin(rotation)
        x = points[:, 0].copy()
        y = points[:, 1].copy()
        points[:, 0] = x * cosine - y * sine
        points[:, 1] = x * sine + y * cosine

        direction_y, direction_z = points[9, 1], points[9, 2]
        scale = math.hypot(direction_y, direction_z)
        if scale < 1e-8:
            raise ValueError("wrist and middle-finger MCP are too close to normalize")

        rotation = -math.atan2(direction_z, direction_y)
        c, s = math.cos(rotation), math.sin(rotation)
        y = points[:, 1].copy()
        z = points[:, 2].copy()
        points[:, 1] = y * c - z * s
        points[:, 2] = y * s + z * c
        points /= scale

        long_axis = points[9] - points[0]
        palm_width = points[17] - points[5]
        palm_normal = np.cross(palm_width, long_axis)
        direction_x, direction_z = float(palm_normal[0]), float(palm_normal[2])
        if math.hypot(direction_x, direction_z) < 1e-8:
            raise ValueError("palm normal is too small to determine hand orientation")

        # Rotate the palm normal in XZ onto -Z, MediaPipe's camera-facing side.
        rotation = math.atan2(-direction_x, -direction_z)
        cosine, sine = math.cos(rotation), math.sin(rotation)
        x = points[:, 0].copy()
        z = points[:, 2].copy()
        points[:, 0] = x * cosine - z * sine
        points[:, 2] = x * sine + z * cosine

        angle_features = np.asarray(
            [math.sin(original_angle), math.cos(original_angle)],
            dtype=np.float64,
        )
        features = np.concatenate((points.reshape(-1), angle_features))
        return features, original_angle

    def normalize_lefthand_landmarks(self, landmarks):
        features, og_angle = self.normalize_landmarks(landmarks)
        for i in range(0,64,3):
            features[i] = -features[i]
        return features, -og_angle

    def saveCoordinates(self,coordinates):
        if len(coordinates) < 21:
            raise ValueError("missing coords")
        if len(coordinates) > 21:
            raise ValueError("more coordinates than expected")

        for i in range(21):
            savedC = self.coordinates[i]
            curC = coordinates[i]
            savedC['x'] , savedC['y'] = curC['x'], curC['y']
        
    def processCoordinates(self,char: str, n:int): 
        if not (0<n<101):
            raise ValueError('Invalid Index')
        if char not in self.alphabet:
            raise ValueError("char not in dataset")   
        FILE_PATH = LANDMARK_PATH / f'{char}{n:05d}.json'
        with open(str(FILE_PATH), 'r', encoding='utf-8') as file:
            data = json.load(file)
        input_coordinates = data["normalized_landmarks"]
        self.saveCoordinates(input_coordinates)

    def handAngleFromCoords(self, coordinates):
        if len(coordinates) != 21:
            raise ValueError("There must be 21 coordinate points")
        base = self.coordinates
        wCoords, mCoords = base[0], base[9]
        cmp = [mCoords['x'] - wCoords['x'], mCoords['y'] - wCoords['y']]
        v1 = np.array(self.baseVector)
        v2 = np.array(cmp)

        dot_product = np.dot(v1, v2)
        mag1 = np.linalg.norm(v1)
        mag2 = np.linalg.norm(v2)
        if mag1 == 0 or mag2 == 0:
            return 0.0
            
        # Calculate cosine and clamp to [-1, 1]
        cos_angle = dot_product / (mag1 * mag2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        
        # Return angle in radians (or degrees)
        if cmp[0] > 0:
            return -np.arccos(cos_angle)
        return np.arccos(cos_angle)
        

    def normalizedRotation(self, char:str, n:int):
        self.processCoordinates(char, n)
        coords = self.coordinates
        mx,my = self.coordinates[9]['x'], self.coordinates[9]['y']
        mult = .25 / (mx**2 + my**2)**(0.5) 
        angle = self.handAngleFromCoords(coords)
        cos, sin = np.cos(-angle), np.sin(-angle)
        newCoords = [{'id': i,'x':0,'y':0} for i in range(21)]

        for i in range(1,21):
            p = coords[i]
            newP = newCoords[i]
            x, y = p['x'], p['y']
            if x == y == 0:
                continue
            newX, newY = x*cos - y*sin, x*sin + y*cos
            newP['x'], newP['y'] = newX*mult, newY*mult
        return (newCoords,angle)

    def saveNormalizedRotationJSON(self, char: str, n:int):
        result, angle = self.normalizedRotation(char, n)
        if len(result) == 0:
            file_path = ERROR_PATH / f'{char}{n:05d}.json'
            data_new = {}
        else:
            file_path = RESULT_PATH / f'{char}{n:05d}.json'
            wrist = result[0]
            wrist_coords = (wrist['x'], wrist['y'])
            data_new = {
                "class" : char,
                "id": n,
                "rotated_landmarks":result,
                "angle": angle
                }
            
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            data = {}  # or [] if you expect a list
        else:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

        data = data_new

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)
        return (file_path, len(result) > 0)

def testJson():
    test = Normaliser()
    test.saveNormalizedRotationJSON('A',2)

def testNormalizer():
    test = Normaliser()
    print(test.normalize_landmarks)

if __name__ == '__main__':
    testJson()



            



    





