import unittest

from version_rag.versioning import VersionConstraint, version_compatibility_score


class VersioningTest(unittest.TestCase):
    def test_constraint_matches_ranges(self):
        self.assertTrue(VersionConstraint(">=2,<3").matches("2.5"))
        self.assertFalse(VersionConstraint(">=2,<3").matches("1.10"))
        self.assertTrue(VersionConstraint("<1").matches("0.28"))
        self.assertFalse(VersionConstraint("<1").matches("1.0"))

    def test_compatibility_score(self):
        score, reason = version_compatibility_score(">=1,<2", "1.5")
        self.assertEqual(score, 1.0)
        self.assertEqual(reason, "version-compatible")
        score, reason = version_compatibility_score(">=1,<2", "2.0")
        self.assertEqual(score, -1.0)
        self.assertEqual(reason, "version-incompatible")


if __name__ == "__main__":
    unittest.main()

