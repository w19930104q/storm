"""
Test suite: Retrieval cache consistency across question changes.

Covers the bug where the same topic with different follow-up questions
returns stale results due to LM LRU-cache leakage and Information-object
merge semantics that silently discard updated title/description/meta.

Scenarios
---------
1. Two adjacent questions (same topic)  – verify recall, rerank, and
   generated report are consistent with the latest query.
2. Repeated question (identical prompt) – verify the cache does not
   regress results when legitimate cache hits occur.
3. Empty-result query                   – verify graceful degradation
   without stale leftovers from prior searches.
"""

import copy
import json
import sys
import os
import unittest
from unittest.mock import MagicMock, patch, PropertyMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from knowledge_storm.interface import Retriever, Information
from knowledge_storm.storm_wiki.modules.storm_dataclass import (
    StormInformationTable,
    DialogueTurn,
    StormArticle,
)
from knowledge_storm.lm import clear_lm_cache


def _make_info(url, title, description, snippets, meta=None):
    return Information(
        url=url,
        title=title,
        description=description,
        snippets=snippets,
        meta=meta or {},
    )


def _make_turn(search_results):
    return DialogueTurn(
        agent_utterance='response',
        user_utterance='question',
        search_queries=['q'],
        search_results=search_results,
    )


def _table_from_conversations(convs):
    return StormInformationTable(conversations=convs)


class TestConstructUrlToInfo(unittest.TestCase):

    def test_adjacent_questions_update_title_and_meta(self):
        turn1 = _make_turn([
            _make_info('http://a', 'Old Title', 'Old desc', ['s1'], {'query': 'old_q', 'question': 'Q1'}),
        ])
        turn2 = _make_turn([
            _make_info('http://a', 'New Title', 'New desc', ['s2'], {'query': 'new_q', 'question': 'Q2'}),
        ])
        table = _table_from_conversations([('', [turn1, turn2])])
        info = table.url_to_info['http://a']
        self.assertEqual(info.title, 'New Title')
        self.assertEqual(info.description, 'New desc')
        self.assertCountEqual(info.snippets, ['s1', 's2'])
        self.assertEqual(info.meta.get('query'), 'new_q')
        self.assertEqual(info.meta.get('question'), 'Q2')

    def test_repeated_question_no_regression(self):
        turn1 = _make_turn([
            _make_info('http://b', 'T', 'D', ['s'], {'query': 'q', 'question': 'Q'}),
        ])
        turn2 = _make_turn([
            _make_info('http://b', 'T', 'D', ['s'], {'query': 'q', 'question': 'Q'}),
        ])
        table = _table_from_conversations([('', [turn1, turn2])])
        info = table.url_to_info['http://b']
        self.assertEqual(info.title, 'T')
        self.assertEqual(info.snippets, ['s'])

    def test_empty_result_does_not_poison_existing(self):
        turn1 = _make_turn([
            _make_info('http://c', 'Existing', 'Desc', ['s1'], {'query': 'q1'}),
        ])
        turn2 = _make_turn([])
        table = _table_from_conversations([('', [turn1, turn2])])
        self.assertIn('http://c', table.url_to_info)
        self.assertEqual(table.url_to_info['http://c'].title, 'Existing')


class TestMergeNewInfoToReferences(unittest.TestCase):

    def setUp(self):
        self.article = StormArticle(topic_name='TestTopic')

    def test_adjacent_questions_update_reference(self):
        info1 = _make_info('http://x', 'Old', 'old-desc', ['s1'], {'query': 'old'})
        info2 = _make_info('http://x', 'New', 'new-desc', ['s2'], {'query': 'new'})
        self.article._merge_new_info_to_references([info1])
        self.assertIn('http://x', self.article.reference['url_to_info'])
        self.assertEqual(self.article.reference['url_to_info']['http://x'].title, 'Old')
        self.article._merge_new_info_to_references([info2])
        ref = self.article.reference['url_to_info']['http://x']
        self.assertEqual(ref.title, 'New')
        self.assertEqual(ref.description, 'new-desc')
        self.assertCountEqual(ref.snippets, ['s1', 's2'])

    def test_repeated_question_idempotent(self):
        info = _make_info('http://y', 'T', 'D', ['s'], {'query': 'q'})
        self.article._merge_new_info_to_references([info])
        self.article._merge_new_info_to_references([info])
        ref = self.article.reference['url_to_info']['http://y']
        self.assertEqual(ref.title, 'T')
        self.assertEqual(ref.snippets, ['s'])


class TestRetrieverQuestionMeta(unittest.TestCase):

    def test_question_propagated_to_meta(self):
        mock_rm = MagicMock()
        mock_rm.return_value = [
            {'url': 'http://z', 'title': 'T', 'description': 'D', 'snippets': ['s']}
        ]
        retriever = Retriever(rm=mock_rm, max_thread=1)
        results = retriever.retrieve(
            query='search query', exclude_urls=[], question='What is X?'
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].meta.get('question'), 'What is X?')
        self.assertEqual(results[0].meta.get('query'), 'search query')


class TestClearLmCache(unittest.TestCase):

    def test_cache_clear_is_callable_and_idempotent(self):
        clear_lm_cache()
        clear_lm_cache()


class TestEndToEndSimulation(unittest.TestCase):

    def setUp(self):
        clear_lm_cache()

    def _build_table(self, turns_spec):
        turns = [_make_turn(results) for results in turns_spec]
        return _table_from_conversations([('', turns)])

    def test_full_pipeline_adjacent_questions(self):
        table = self._build_table([
            [
                _make_info('http://a', 'Title-A1', 'desc', ['a1'], {'query': 'q1', 'question': 'Q1'}),
                _make_info('http://b', 'Title-B',  'desc', ['b1'], {'query': 'q1', 'question': 'Q1'}),
            ],
            [
                _make_info('http://a', 'Title-A2', 'desc-new', ['a2'], {'query': 'q2', 'question': 'Q2'}),
                _make_info('http://c', 'Title-C',  'desc',     ['c1'], {'query': 'q2', 'question': 'Q2'}),
            ],
        ])
        self.assertEqual(table.url_to_info['http://a'].title, 'Title-A2')
        self.assertEqual(table.url_to_info['http://a'].description, 'desc-new')
        self.assertCountEqual(table.url_to_info['http://a'].snippets, ['a1', 'a2'])
        self.assertIn('http://b', table.url_to_info)
        self.assertEqual(table.url_to_info['http://b'].title, 'Title-B')
        self.assertIn('http://c', table.url_to_info)
        table.prepare_table_for_retrieval()
        reranked = table.retrieve_information(queries=['Title-A2'], search_top_k=2)
        urls = {info.url for info in reranked}
        self.assertIn('http://a', urls)

    def test_full_pipeline_repeated_question(self):
        table = self._build_table([
            [_make_info('http://r', 'R', 'd', ['s1'], {'query': 'q', 'question': 'Q'})],
            [_make_info('http://r', 'R', 'd', ['s1'], {'query': 'q', 'question': 'Q'})],
        ])
        info = table.url_to_info['http://r']
        self.assertEqual(info.title, 'R')
        self.assertEqual(info.snippets, ['s1'])

    def test_full_pipeline_empty_result_preserves_prior(self):
        table = self._build_table([
            [_make_info('http://e', 'E', 'd', ['e1'], {'query': 'q', 'question': 'Q1'})],
            [],
        ])
        self.assertIn('http://e', table.url_to_info)
        self.assertEqual(table.url_to_info['http://e'].title, 'E')

    def test_full_pipeline_empty_then_data(self):
        table = self._build_table([
            [],
            [_make_info('http://f', 'F', 'd', ['f1'], {'query': 'q', 'question': 'Q2'})],
        ])
        self.assertIn('http://f', table.url_to_info)

    def test_report_generation_with_article_references(self):
        article = StormArticle(topic_name='Test')
        info_batch1 = [
            _make_info('http://g', 'Old Title', 'old', ['g1'], {'query': 'q1', 'question': 'Q1'}),
        ]
        article.update_section(
            current_section_content='Some text [1]',
            current_section_info_list=info_batch1,
        )
        info_batch2 = [
            _make_info('http://g', 'New Title', 'new', ['g2'], {'query': 'q2', 'question': 'Q2'}),
        ]
        article.update_section(
            current_section_content='More text [1]',
            current_section_info_list=info_batch2,
        )
        ref = article.reference['url_to_info']['http://g']
        self.assertEqual(ref.title, 'New Title')
        self.assertEqual(ref.description, 'new')
        self.assertCountEqual(ref.snippets, ['g1', 'g2'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
