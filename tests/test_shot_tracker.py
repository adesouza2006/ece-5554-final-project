import unittest
from src.shot_tracking.shot_tracker import ShotTracker, make_zones


class ShotTrackerTests(unittest.TestCase):
    def tracker(self, **options):
        tracker = ShotTracker(**options)
        tracker.shooter_boundary = 100
        tracker.rim_zone = (280, 80, 340, 140)
        tracker.safe_zone = (290, 140, 330, 220)
        return tracker

    def feed(self, tracker, points):
        for frame, point in enumerate(points):
            tracker.update(point, frame)

    def test_make_finishes_only_on_return(self):
        tracker = self.tracker()
        self.feed(tracker, [(100, 300), (200, 120), (310, 110), None, None, (310, 170)])
        self.assertTrue(tracker.confirmed)
        self.assertEqual(tracker.outcomes, [])
        record = tracker.update((80, 300), 6)
        self.assertEqual(record['outcome'], 'make')
        self.assertTrue(tracker.ready)

    def test_bounce_remains_one_attempt(self):
        tracker = self.tracker()
        self.feed(tracker, [(100, 300), (310, 110), None, None,
                            (350, 70), (310, 110), None, None, (310, 180), (80, 300)])
        self.assertEqual(tracker.outcomes, [{'attempt': 1, 'outcome': 'make'}])

    def test_miss_and_disappearance_away_from_rim(self):
        tracker = self.tracker()
        self.feed(tracker, [(100, 300), (180, 50), None, None, (310, 180), (80, 300)])
        self.assertEqual(tracker.outcomes[0]['outcome'], 'miss')

    def test_single_missing_frame_does_not_confirm(self):
        tracker = self.tracker()
        self.feed(tracker, [(100, 300), (310, 110), None, (310, 180), (80, 300)])
        self.assertEqual(tracker.outcomes[0]['outcome'], 'miss')

    def test_left_handed_zone(self):
        tracker = self.tracker(handedness='left')
        self.feed(tracker, [(120, 300), (80, 100)])
        self.assertTrue(tracker.active)
        self.assertEqual(tracker.update((120, 300), 2)['outcome'], 'miss')

    def test_unarmed_ball_does_not_start_attempt(self):
        tracker = self.tracker()
        self.feed(tracker, [(310, 110), None, None, (310, 180)])
        self.assertFalse(tracker.active)
        self.assertEqual(tracker.outcomes, [])

    def test_optional_net_motion(self):
        tracker = self.tracker(require_net_motion=True)
        self.feed(tracker, [(100, 300), (310, 110), None, None, (310, 180)])
        self.assertFalse(tracker.confirmed)
        tracker.update((310, 110), 5)
        tracker.update(None, 6, net_moved=True)
        tracker.update(None, 7)
        tracker.update((310, 180), 8)
        self.assertTrue(tracker.confirmed)

    def test_clip_ending(self):
        tracker = self.tracker()
        self.feed(tracker, [(100, 300), (200, 100)])
        self.assertEqual(tracker.finish(incomplete=True)['outcome'], 'uncertain')
        tracker = self.tracker()
        self.feed(tracker, [(100, 300), (310, 110), None, None, (310, 180)])
        self.assertEqual(tracker.finish(incomplete=True)['outcome'], 'make')

    def test_zone_clipping(self):
        near, safe = make_zones((0, 10, 40, 20), 100, 60, .35, 1.5)
        self.assertEqual(near[0], 0)
        self.assertEqual(safe[3], 59)


if __name__ == '__main__':
    unittest.main()
