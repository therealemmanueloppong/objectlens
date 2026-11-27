import unittest
from pathlib import Path

import cv2

from objectlens.announcer import Announcer
from objectlens.detector import ObjectDetector

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "cats.jpg"


class AnnouncerTests(unittest.TestCase):
    def test_label_is_announced_only_after_it_is_steady(self):
        announcer = Announcer(window=10, needed=6)
        heard = []
        for _ in range(5):
            heard += announcer.update(["cup"])[0]
        self.assertEqual(heard, [])
        self.assertEqual(announcer.update(["cup"])[0], ["cup"])

    def test_label_is_not_announced_twice_while_visible(self):
        announcer = Announcer(window=10, needed=6)
        for _ in range(6):
            announcer.update(["cup"])
        self.assertEqual(announcer.update(["cup"]), ([], []))

    def test_flicker_is_ignored(self):
        announcer = Announcer(window=10, needed=6)
        for frame in range(20):
            self.assertEqual(announcer.update(["cup"] if frame % 4 == 0 else [])[0], [])

    def test_label_leaves_then_is_announced_again(self):
        announcer = Announcer(window=4, needed=3)
        for _ in range(3):
            announcer.update(["cup"])
        gone = []
        for _ in range(4):
            gone += announcer.update([])[1]
        self.assertEqual(gone, ["cup"])
        again = []
        for _ in range(3):
            again += announcer.update(["cup"])[0]
        self.assertEqual(again, ["cup"])


class DetectorTests(unittest.TestCase):
    def test_finds_two_cats_and_two_remotes(self):
        found = [item.label for item in ObjectDetector().detect(cv2.imread(str(SAMPLE)))]
        self.assertEqual(found.count("cat"), 2)
        self.assertEqual(found.count("remote"), 2)

    def test_boxes_stay_inside_the_picture(self):
        frame = cv2.imread(str(SAMPLE))
        height, width = frame.shape[:2]
        for item in ObjectDetector().detect(frame):
            self.assertTrue(0 <= item.left < item.right < width)
            self.assertTrue(0 <= item.top < item.bottom < height)

    def test_blank_frame_has_no_detections(self):
        import numpy as np
        self.assertEqual(ObjectDetector().detect(np.zeros((480, 640, 3), np.uint8)), [])


if __name__ == "__main__":
    unittest.main()


class TeachingTests(unittest.TestCase):
    def test_taught_object_is_remembered_and_forgotten(self):
        import tempfile
        import numpy as np
        from objectlens.memory import TaughtMemory
        with tempfile.TemporaryDirectory() as folder:
            memory = TaughtMemory(Path(folder) / "taught.npz")
            wallet_look = np.zeros(512, dtype=np.float32)
            wallet_look[0] = 1
            memory.teach("My Wallet", [wallet_look])
            self.assertEqual(memory.best_match(wallet_look)[0], "my wallet")
            other = np.zeros(512, dtype=np.float32)
            other[1] = 1
            self.assertIsNone(memory.best_match(other))
            self.assertEqual(TaughtMemory(Path(folder) / "taught.npz").known_names(), ["my wallet"])
            self.assertEqual(memory.forget("my wallet"), 1)
            self.assertIsNone(memory.best_match(wallet_look))

    def test_recognizer_uses_what_it_was_taught(self):
        import tempfile
        from objectlens.memory import TaughtMemory
        from objectlens.recognizer import Recognizer
        frame = cv2.imread(str(SAMPLE))
        with tempfile.TemporaryDirectory() as folder:
            recognizer = Recognizer(memory=TaughtMemory(Path(folder) / "taught.npz"))
            recognizer.recognize(frame, name_limit=None)
            self.assertGreater(recognizer.teach_nearest_to_centre(frame, "my pet"), 0)
            recognizer.previous = []
            labels = [item.label for item in recognizer.recognize(frame, name_limit=None)]
            self.assertIn("my pet", labels)


class VocabularyTests(unittest.TestCase):
    def test_library_is_large_and_knows_wallets(self):
        from objectlens.vocabulary import Vocabulary
        vocabulary = Vocabulary()
        self.assertGreater(len(vocabulary.names), 1500)
        self.assertIn("wallet", vocabulary.names)
        self.assertIn("computer mouse", vocabulary.names)

    @unittest.skipUnless((SAMPLE.parent / "wallet_crop.jpg").exists(), "private sample photo not in the repo")
    def test_wallet_photo_is_named_a_wallet(self):
        from objectlens.clip import ImageEncoder
        from objectlens.vocabulary import Vocabulary
        crop = cv2.imread(str(SAMPLE.parent / "wallet_crop.jpg"))
        best = Vocabulary().top(ImageEncoder().encode([crop])[0], count=3)
        self.assertIn("wallet", " ".join(name for name, _ in best))
