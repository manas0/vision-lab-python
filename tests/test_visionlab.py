import unittest
from visionlab.image import Image, normalize
from visionlab.filters import sobel_edges
from visionlab.features import histogram
from visionlab.classifier import KNNImageClassifier
from visionlab.metrics import accuracy, confusion_matrix

class VisionTests(unittest.TestCase):
    def test_histogram_and_edges(self):
        img = normalize(Image(2,2,(0,1,2,3)))
        self.assertAlmostEqual(sum(histogram(img)), 1.0)
        self.assertEqual(sobel_edges(img).width, 2)

    def test_classifier_metrics(self):
        dark = Image(2,2,(0,0,0,0))
        bright = Image(2,2,(1,1,1,1))
        clf = KNNImageClassifier(k=1).fit([dark, bright], ['dark', 'bright'])
        pred = clf.predict([dark, bright])
        self.assertEqual(accuracy(['dark','bright'], pred), 1.0)
        self.assertEqual(confusion_matrix(['dark'], ['dark'])['dark']['dark'], 1)

if __name__ == "__main__":
    unittest.main()
