from landmarkprocessing import Landmarker
from landmarknormaliser import Normaliser

def testVectorOutputPipeline():
    processor = Landmarker()
    normaliser = Normaliser()

    og_landmarks = processor.generateLandmark('A',2).hand_landmarks[0]
    normalized_landmarks = normaliser.normalize_lefthand_landmarks(og_landmarks)
    print(normalized_landmarks)

if __name__ == '__main__':
    testVectorOutputPipeline()