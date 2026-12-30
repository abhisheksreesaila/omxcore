"""F-293: which columns of a file named in FROM a statement can read, told from its words alone.

The files are loaded before the statement is bound (the binder needs their columns), so this looks at the text: a column is decoded when
its name occurs anywhere in the statement, as any table's column, an alias or a word of the language. That is never too few: a column
the engine reads was named. Where a column can be read without its name (`*`, an ASOF join, which copies its sides whole) every column is
decoded, and so it is when the text cannot be read as tokens."""
from .sql import lex_sql, lower_ascii, _reserved, Token, T_IDENT, T_QIDENT, T_SYM, T_EOF


def _is_operand_end(t: Token) -> Bool:
    """Whether a `*` after this token multiplies: the token ends a value."""
    if t.kind == T_SYM:
        return t.text == ")" or t.text == "]" or t.text == "?"
    if t.kind == T_IDENT:
        return not _reserved(t.up) and t.up != "DISTINCT" and t.up != "ALL"
    return t.kind != T_EOF


def names_in(text: String) -> Optional[List[String]]:
    """The names that occur in `text`, lower case; None when it may read a column it does not name."""
    var toks: List[Token]
    try:
        toks = lex_sql(text)
    except:
        return None
    var out = List[String]()
    for i in range(len(toks)):
        ref t = toks[i]
        if t.kind == T_SYM and t.text == "*":
            var counted = i >= 2 and toks[i - 1].kind == T_SYM and toks[i - 1].text == "(" and toks[i - 2].kind == T_IDENT and toks[i - 2].up == "COUNT"
            if not counted and (i == 0 or not _is_operand_end(toks[i - 1])):
                return None
        elif t.kind == T_IDENT and t.up == "ASOF":
            return None
        elif t.kind == T_IDENT or t.kind == T_QIDENT:
            var name = lower_ascii(t.text)
            if name not in out:
                out.append(name^)
    return out^
