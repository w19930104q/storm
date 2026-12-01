"""End-to-end tests for reference/citation stability across polish and continuation.

Reproduces and verifies fixes for:
1. update_citation_index substring bug ([1] matching inside [11])
2. reorder_reference_index silently keeping hallucinated citations
3. Polish losing references while citations remain in text
4. Continuation keeping stable numbering for existing citations
"""

import copy
import pytest
from knowledge_storm.interface import Information
from knowledge_storm.storm_wiki.modules.storm_dataclass import StormArticle
from knowledge_storm.utils import ArticleTextProcessing


def make_info(url, snippets=None, title="Test", description=""):
    return Information(
        url=url,
        description=description,
        snippets=snippets or [f"Snippet from {url}"],
        title=title,
    )


def make_article_with_sections(topic, sections_data):
    """Build a StormArticle with given sections, each having content and info_list."""
    article = StormArticle(topic_name=topic)
    for sec_name, content, info_list in sections_data:
        article.update_section(
            current_section_content=content,
            current_section_info_list=info_list,
            parent_section_name=topic,
        )
    return article


class TestUpdateCitationIndexSubstring:
    """Verify update_citation_index does not match [1] inside [11], [12], etc."""

    def test_single_digit_not_matched_inside_multi_digit(self):
        text = "See [1] and [11] and [12] and [21]."
        mapping = {1: 5}
        result = ArticleTextProcessing.update_citation_index(text, mapping)
        assert "[5]" in result
        assert "[11]" in result
        assert "[12]" in result
        assert "[21]" in result
        assert "[1]" not in result

    def test_no_false_match_on_partial(self):
        text = "[1] is different from [10] or [100]."
        mapping = {1: 3, 10: 7}
        result = ArticleTextProcessing.update_citation_index(text, mapping)
        assert "[3]" in result
        assert "[7]" in result
        assert "[100]" in result
        assert "[1]" not in result
        assert "[10]" not in result

    def test_mapping_keeps_other_numbers_intact(self):
        text = "Refs: [1][2][3] and text [11]."
        mapping = {1: 10, 2: 20, 3: 30}
        result = ArticleTextProcessing.update_citation_index(text, mapping)
        assert "[10]" in result
        assert "[20]" in result
        assert "[30]" in result
        assert "[11]" in result


class TestReorderReferenceIndex:
    """Verify reorder_reference_index handles edge cases correctly."""

    def test_hallucinated_citation_removed_from_text(self):
        """Citations not in reference dict should be stripped from text."""
        info_a = make_info("http://a.com")
        info_b = make_info("http://b.com")
        article = make_article_with_sections("Topic", [
            ("# Sec1", "Text with [1] and [2] and [99].", [info_a, info_b]),
        ])
        article.reorder_reference_index()
        text = article.to_string()
        assert "[99]" not in text
        assert "[1]" in text
        assert "[2]" in text

    def test_gap_in_citations_compacted(self):
        """If citations [1] and [3] exist but [2] is missing, renumber to [1][2]."""
        info_a = make_info("http://a.com")
        info_b = make_info("http://b.com")
        info_c = make_info("http://c.com")
        article = make_article_with_sections("Topic", [
            ("# Sec1", "See [1]. And also [3].", [info_a, info_b, info_c]),
        ])
        article.reorder_reference_index()
        text = article.to_string()
        assert "[2]" in text
        assert "[3]" not in text

    def test_unused_reference_removed(self):
        """A URL whose citation never appears in text should be dropped."""
        info_a = make_info("http://a.com")
        info_b = make_info("http://b.com")
        info_c = make_info("http://c.com")
        article = make_article_with_sections("Topic", [
            ("# Sec1", "Only [1] and [3].", [info_a, info_b, info_c]),
        ])
        article.reorder_reference_index()
        assert "http://a.com" in article.reference["url_to_unified_index"]
        assert "http://c.com" in article.reference["url_to_unified_index"]
        assert "http://b.com" not in article.reference["url_to_unified_index"]


class TestPolishPreservesReferences:
    """Simulate what polish does and verify references are not lost."""

    def test_polish_keeps_all_cited_references(self):
        """After polish + reorder, every citation in text has a reference entry."""
        info_a = make_info("http://a.com", ["snippet A1", "snippet A2"])
        info_b = make_info("http://b.com", ["snippet B1"])
        info_c = make_info("http://c.com", ["snippet C1", "snippet C2"])
        article = make_article_with_sections("Topic", [
            ("# Sec1", "Point one [1]. Point two [2]. Point three [3].",
             [info_a, info_b, info_c]),
        ])

        polished = copy.deepcopy(article)
        polished_article_dict = ArticleTextProcessing.parse_article_into_dict(
            article.to_string()
        )
        polished.insert_or_create_section(article_dict=polished_article_dict)
        polished.post_processing()

        text = polished.to_string()
        citations = ArticleTextProcessing.parse_citation_indices(text)
        ref_indices = set(polished.reference["url_to_unified_index"].values())
        for c in citations:
            assert c in ref_indices, f"Citation [{c}] has no reference entry"

    def test_polish_drops_unreferenced_url(self):
        """A URL never cited should be absent after reorder."""
        info_a = make_info("http://a.com")
        info_b = make_info("http://b.com")
        article = make_article_with_sections("Topic", [
            ("# Sec1", "Only [1].", [info_a, info_b]),
        ])
        polished = copy.deepcopy(article)
        polished_dict = ArticleTextProcessing.parse_article_into_dict(
            article.to_string()
        )
        polished.insert_or_create_section(article_dict=polished_dict)
        polished.post_processing()
        assert "http://a.com" in polished.reference["url_to_unified_index"]
        assert "http://b.com" not in polished.reference["url_to_unified_index"]


class TestContinuationStable:
    """Appending a section should not disrupt existing citation numbering."""

    def test_append_section_keeps_existing_numbers_stable(self):
        """Existing citations stay the same after adding a new section."""
        info_a = make_info("http://a.com", ["snippet A"])
        info_b = make_info("http://b.com", ["snippet B"])
        article = make_article_with_sections("Topic", [
            ("# Sec1", "First point [1]. Second point [2].", [info_a, info_b]),
        ])
        article.post_processing()

        text_before = article.to_string()
        ref_count_before = len(article.reference["url_to_unified_index"])

        info_c = make_info("http://c.com", ["snippet C"])
        article.update_section(
            current_section_content="# Sec2\nNew point [1].",
            current_section_info_list=[info_c],
            parent_section_name="Topic",
        )

        text_after = article.to_string()
        ref_count_after = len(article.reference["url_to_unified_index"])

        assert ref_count_after == ref_count_before + 1
        assert "[1]" in text_after
        assert "[2]" in text_after

    def test_full_pipeline_two_drafts_polish_continuation(self):
        """Complete pipeline: two drafts -> polish -> append section."""
        info_a = make_info("http://a.com", ["sA1", "sA2"])
        info_b = make_info("http://b.com", ["sB1"])
        info_c = make_info("http://c.com", ["sC1", "sC2"])
        info_d = make_info("http://d.com", ["sD1"])

        article = make_article_with_sections("Topic", [
            ("# Background", "Background info [1] and [2].", [info_a, info_b]),
            ("# Analysis", "Analysis cites [1] and [3].", [info_a, info_c]),
        ])
        article.post_processing()

        polished = copy.deepcopy(article)
        polished_dict = ArticleTextProcessing.parse_article_into_dict(
            article.to_string()
        )
        polished.insert_or_create_section(article_dict=polished_dict)
        polished.post_processing()

        text_polished = polished.to_string()
        citations = ArticleTextProcessing.parse_citation_indices(text_polished)
        ref_indices = set(polished.reference["url_to_unified_index"].values())
        for c in citations:
            assert c in ref_indices, f"After polish: citation [{c}] missing reference"

        polished.update_section(
            current_section_content="# New Findings\nNew evidence [1].",
            current_section_info_list=[info_d],
            parent_section_name="Topic",
        )

        text_final = polished.to_string()
        citations_final = ArticleTextProcessing.parse_citation_indices(text_final)
        ref_indices_final = set(
            polished.reference["url_to_unified_index"].values()
        )
        for c in citations_final:
            assert (
                c in ref_indices_final
            ), f"Final: citation [{c}] missing reference"

        cited = set(citations_final)
        for idx in ref_indices_final:
            assert idx in cited, f"Reference [{idx}] not cited in text"


class TestUpdateSectionRangeBug:
    """Verify the fix: citation [N] is valid when info_list has N items."""

    def test_last_citation_index_preserved(self):
        """When info_list has 3 items, [3] should be kept (not stripped as hallucinated)."""
        info_a = make_info("http://a.com")
        info_b = make_info("http://b.com")
        info_c = make_info("http://c.com")
        article = StormArticle(topic_name="Topic")
        article.update_section(
            current_section_content="# Sec\nCites [1] and [3].",
            current_section_info_list=[info_a, info_b, info_c],
            parent_section_name="Topic",
        )
        text = article.to_string()
        assert "[3]" in text, "[3] should be preserved when info_list has 3 items"
        assert "[1]" in text

    def test_beyond_range_citation_stripped(self):
        """Citation [5] with only 3 info items should be removed."""
        info_a = make_info("http://a.com")
        info_b = make_info("http://b.com")
        info_c = make_info("http://c.com")
        article = StormArticle(topic_name="Topic")
        article.update_section(
            current_section_content="# Sec\nCites [1] and [5].",
            current_section_info_list=[info_a, info_b, info_c],
            parent_section_name="Topic",
        )
        text = article.to_string()
        assert "[1]" in text
        assert "[5]" not in text
