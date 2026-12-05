from modules.spell_corrector import SpellCorrector


class _StubSpellChecker:
    def correction(self, word: str):
        return {"helo": "hello"}.get(word, word)

    def candidates(self, word: str):
        return {"hello", "help"} if word == "helo" else set()


def test_spell_corrector_skips_digits_and_blank():
    corrector = SpellCorrector()
    corrector._spellchecker = _StubSpellChecker()
    assert corrector.correct("") == ""
    assert corrector.correct("   ") == ""
    assert corrector.correct("12345") == "12345"
    assert corrector.suggestions("12345") == []


def test_spell_corrector_preserves_case():
    corrector = SpellCorrector()
    corrector._spellchecker = _StubSpellChecker()
    assert corrector.correct("HELO") == "HELLO"
    assert corrector.correct("Helo") == "Hello"
    assert corrector.correct("helo") == "hello"
    assert set(corrector.suggestions("helo")) == {"hello", "help"}
