"""Reviewed training edits keyed by document, character offset and context."""

START_WORDS = {(4, 973): "SEARCH", (24, 1894): "Programming", (156, 5328): "Bachelor"}
END_WORDS = {(40, 126): "years", (46, 1794): "Applications", (152, 35): "months"}
FALSE_SKILLS = {(80, 4068): "Core Java", (80, 3813): "Cart button"}


def reviewed_span(text, index, span, counts, review):
    s, e, kind = span
    key = index, s
    if key in START_WORDS and text.startswith(START_WORDS[key], s - 1):
        s -= 1
    elif key in END_WORDS and text[:e + 1].endswith(END_WORDS[key]):
        e += 1
    elif (key in FALSE_SKILLS and kind == "Skills" and text[s:e] == "C"
          and text.startswith(FALSE_SKILLS[key], s)):
        counts["false_skill_removed"] += 1
        review.append(dict(document=index, reason="false_skill", excluded=span))
        return None
    else:
        return span
    counts["partial_word_fixed"] += 1
    review.append(dict(document=index, reason="partial_word", original=span, corrected=(s, e, kind)))
    return s, e, kind
