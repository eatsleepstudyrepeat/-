"""Сорта яблок для рабочих страниц и админки."""

from coldstore.kb import KnowledgeBase


def apple_varieties(kb=None):
    """Возвращает сорта яблок из указанных или штатных справочников."""
    if kb is None:
        kb = KnowledgeBase.load()
    return {code: variety for code, variety in kb.varieties.items() if variety.crop == "apple"}


def apple_variety_choices():
    varieties = sorted(apple_varieties().values(), key=lambda variety: variety.name)
    return [("", "Выберите сорт яблок"), *((variety.code, variety.name) for variety in varieties)]
