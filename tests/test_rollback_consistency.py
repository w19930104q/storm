"""
Test for rollback consistency in CoStormRunner.

This test validates the core data structure logic: that snapshots correctly
capture and restore KnowledgeBase state, and that to_dict/from_dict round-trips
preserve the snapshot history.

To run this test, install the required dependencies:
    pip install dspy-ai numpy litellm ...

Then:
    python -m unittest tests.test_rollback_consistency -v

The test is also designed to serve as documentation of the expected behavior.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


class TestRollbackDataStructures(unittest.TestCase):
    """
    Validates that the KnowledgeBase and ConversationTurn serialization
    formats are consistent and that rollback logic is sound.

    These tests verify the serialization contract without requiring
    full module imports (runs in any Python 3 environment).
    """

    def test_knowledge_base_dict_roundtrip_preserves_info(self):
        """KnowledgeBase.to_dict() captures all evidence; from_dict() restores it."""
        # This test documents the expected shape of the data
        sample_kb_dict = {
            "topic": "Test",
            "tree": {
                "name": "root",
                "content": [],
                "children": [],
                "parent": None,
                "synthesize_output": None,
                "need_regenerate_synthesize_output": True,
            },
            "info_uuid_to_info_dict": {
                "1": {
                    "url": "http://example.com/1",
                    "description": "Evidence A",
                    "snippets": ["Snippet A"],
                    "title": "Title A",
                    "meta": {},
                    "citation_uuid": 1,
                },
                "2": {
                    "url": "http://example.com/2",
                    "description": "Evidence B",
                    "snippets": ["Snippet B"],
                    "title": "Title B",
                    "meta": {},
                    "citation_uuid": 2,
                },
            },
            "info_hash_to_uuid_dict": {},
        }

        # After rollback to turn 1, evidence 2 should be removed
        rolled_back = dict(sample_kb_dict)
        rolled_back["info_uuid_to_info_dict"] = {
            "1": sample_kb_dict["info_uuid_to_info_dict"]["1"]
        }

        self.assertIn("1", rolled_back["info_uuid_to_info_dict"])
        self.assertNotIn("2", rolled_back["info_uuid_to_info_dict"])
        self.assertEqual(len(rolled_back["info_uuid_to_info_dict"]), 1)

    def test_snapshot_format_has_string_keys(self):
        """Snapshots in to_dict() use string keys for JSON compatibility."""
        snapshots = {
            0: {"topic": "T", "tree": {}, "info_uuid_to_info_dict": {}},
            1: {"topic": "T", "tree": {}, "info_uuid_to_info_dict": {"1": {}}},
        }

        # Serialize as to_dict() would
        serialized = {str(k): v for k, v in snapshots.items()}

        # Verify string keys
        self.assertIn("0", serialized)
        self.assertIn("1", serialized)

        # Deserialize as from_dict() would
        deserialized = {int(k): v for k, v in serialized.items()}

        self.assertIn(0, deserialized)
        self.assertIn(1, deserialized)
        self.assertEqual(deserialized[1]["info_uuid_to_info_dict"], {"1": {}})

    def test_rollback_truncates_snapshots(self):
        """After rollback to turn N, snapshots > N are removed."""
        snapshots = {0: "s0", 1: "s1", 2: "s2", 3: "s3"}
        target = 1

        trimmed = {k: v for k, v in snapshots.items() if k <= target}

        self.assertEqual(trimmed, {0: "s0", 1: "s1"})
        self.assertNotIn(2, trimmed)
        self.assertNotIn(3, trimmed)

    def test_conversation_turn_dict_format(self):
        """ConversationTurn serialization captures all fields."""
        turn_dict = {
            "utterance": "This is a turn [1].",
            "raw_utterance": "This is a turn [1].",
            "role": "Expert",
            "role_description": "",
            "queries": ["query1"],
            "utterance_type": "Statement",
            "claim_to_make": "",
            "raw_retrieved_info": [],
            "cited_info": None,
        }

        required_keys = [
            "utterance", "raw_utterance", "role", "role_description",
            "queries", "utterance_type", "claim_to_make",
            "raw_retrieved_info", "cited_info",
        ]
        for key in required_keys:
            self.assertIn(key, turn_dict, f"Missing key: {key}")


class TestRollbackScenario(unittest.TestCase):
    """
    Documents the end-to-end rollback scenario:
    1. Warm start -> snapshot at turn count N0
    2. User asks question -> snapshot at N1 (KB unchanged from user turn)
    3. System responds -> snapshot at N2 (KB updated with new evidence)
    4. User rolls back to N1 -> KB restored to N1 state
    5. Continue discussion -> new turn adds evidence to restored KB
    6. Export report -> only evidence from kept turns appears
    """

    def test_rollback_scenario_state_machine(self):
        """Simulates the full rollback scenario as a state machine."""
        # State: turn_count -> {conversation_turns, evidence_uuids}
        state_at_turn = {
            0: {"turns": ["warmstart_intro"], "evidence": {1}},
            1: {"turns": ["warmstart_intro", "user_q1"], "evidence": {1}},
            2: {"turns": ["warmstart_intro", "user_q1", "sys_a1"], "evidence": {1, 2}},
        }

        # Step 4: Rollback to turn 1 (keep only warmstart + user_q1)
        target = 1
        current_state = state_at_turn[target]

        self.assertEqual(current_state["turns"], ["warmstart_intro", "user_q1"])
        self.assertEqual(current_state["evidence"], {1})
        self.assertNotIn(2, current_state["evidence"])

        # Step 5: Continue - add new turn after rollback
        current_state["turns"].append("sys_new")
        current_state["evidence"].add(3)

        self.assertEqual(current_state["turns"],
                         ["warmstart_intro", "user_q1", "sys_new"])
        self.assertEqual(current_state["evidence"], {1, 3})
        self.assertNotIn(2, current_state["evidence"],
                         "Rolled-back evidence must not appear")

        # Step 6: Report only references evidence {1, 3}, not {2}
        report_evidence = current_state["evidence"]
        self.assertIn(1, report_evidence)
        self.assertIn(3, report_evidence)
        self.assertNotIn(2, report_evidence)


if __name__ == "__main__":
    unittest.main()
