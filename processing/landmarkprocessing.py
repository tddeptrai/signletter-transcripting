import mediapipe as mp
from pathlib import Path
import json, os
import cv2

MODEL_PATH = str(Path(__file__).resolve().parent / "hand_landmarker.task")
RESULT_PATH = Path(__file__).resolve().parent.parent / 'results' / 'landmark'
ERROR_PATH = Path(__file__).resolve().parent.parent / 'results' / 'errors'

class Landmarker:
    def __init__(self, task_path: Path | None = None, num_hands: int = 2, video: bool = False):
        """Create a hand landmarker.

        With ``video=True`` MediaPipe runs in VIDEO mode, which tracks the hand
        across frames; use ``detect_video_frame`` with increasing timestamps.
        """
        if task_path is None:
            task_path = Path(MODEL_PATH)
        self.task_path = Path(task_path)
        if not self.task_path.is_file():
            raise FileNotFoundError(f"MediaPipe task model is missing: {self.task_path}")

        self.BaseOptions = mp.tasks.BaseOptions
        self.HandLandmarker = mp.tasks.vision.HandLandmarker
        self.HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        self.VisionRunningMode = mp.tasks.vision.RunningMode

        self.options = self.HandLandmarkerOptions(
            base_options=self.BaseOptions(model_asset_path=str(self.task_path)),
            running_mode=self.VisionRunningMode.VIDEO if video else self.VisionRunningMode.IMAGE,
            num_hands=num_hands,
        )

        self.landmarker = self.HandLandmarker.create_from_options(self.options)

    def detect_image_path(self, image_path: Path):
        """Detect hands in an image path and return MediaPipe's landmark lists."""
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Could not read image: {image_path}")
        mp_image = mp.Image.create_from_file(str(image_path))
        result = self.landmarker.detect(mp_image)
        return result.hand_landmarks

    def detect_video_frame(self, frame_bgr, timestamp_ms: int):
        """Detect hands in one BGR video frame (VIDEO mode only).

        ``timestamp_ms`` must increase on every call. Returns the full
        MediaPipe result, including world landmarks and handedness.
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        return self.landmarker.detect_for_video(mp_image, int(timestamp_ms))

    def close(self):
        """Release the MediaPipe landmarker resources."""
        self.landmarker.close()
        

    def generateLandmark(self, char: str, n:int):
        PATH = str(Path(__file__).resolve().parent.parent /"dataset" / char/ f'{n:05d}.jpg')
        # Synchronous single-image call (stateless across images)
        mp_image = mp.Image.create_from_file(PATH)
        result = self.landmarker.detect(mp_image)
        return result

    def showLandmark(self, char: str, n: int):
        image_path = (
            Path(__file__).resolve().parent.parent
            / "dataset" / char / f"{n:05d}.jpg"
        )

        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        result = self.generateLandmark(char, n)

        if not result.hand_landmarks:
            print(f"No hand detected in {image_path}")
            return

        # Each hand has 21 landmarks. These pairs connect the wrist,
        # palm, and finger joints.
        connections = (
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17),
        )

        height, width = image.shape[:2]

        for hand in result.hand_landmarks:
            points = [
                (int(point.x * width), int(point.y * height))
                for point in hand
            ]

            for start, end in connections:
                cv2.line(image, points[start], points[end], (0, 255, 0), 2)

            for x, y in points:
                cv2.circle(image, (x, y), 5, (0, 0, 255), -1)

        cv2.imshow(f"Landmarks: {char}{n:05d}", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


    def generateLandmarkJSON(self, char: str, n:int):
        result = self.generateLandmark(char, n)
        if len(result.hand_landmarks) == 0:
            file_path = ERROR_PATH / f'{char}{n:05d}.json'
            data_new = {}
        else:
            file_path = RESULT_PATH / f'{char}{n:05d}.json'
            wrist = result.hand_landmarks[0][0]
            wrist_coords = (wrist.x, wrist.y, wrist.z)
            data_new = {
                "class" : char,
                "id": n,
                "normalized_landmarks":[{'x':landmark.x - wrist_coords[0], 'y':landmark.y - wrist_coords[1], 'z':landmark.z - wrist_coords[2]} for landmark in result.hand_landmarks[0]],
                "actual_landmarks":[{'x':landmark.x, 'y':landmark.y, 'z':landmark.z} for landmark in result.hand_landmarks[0]]
                }
            
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            data = {}  # or [] if you expect a list
        else:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

        data = data_new

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)
        return (file_path, len(result.hand_landmarks) > 0)

    def testDataValid(self, char: str, n:int):
        result = self.generateLandmark(char, n)
        return len(result.hand_landmarks) > 0


        
def testDataSet():
    test = Landmarker()
    alphabet = 'ABCDEFGHIKLMNOPQRSTUVWXY'
    output_path = ERROR_PATH / 'errors.txt'
    invalid_data = []
    for char in alphabet:
        print(f'testing {char}')
        for i in range(1,101):
            if not test.testDataValid(char, i):
                invalid_data.append(f'{char}{i:05d} ')
    invalid_data_str = ''.join(invalid_data)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(invalid_data_str)  

def testOutputCoordinates():
    test = Landmarker()
    print(test.generateLandmark('A',2))

def testJSONOutput():
    test = Landmarker()
    test.generateLandmarkJSON('A',2)
if __name__ == '__main__':
    testOutputCoordinates()
