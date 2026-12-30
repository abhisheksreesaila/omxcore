"""F-293: a query over registered tables as the same query over files."""
import re


def over_files(q, paths):
    """`q` with every table of `paths` in a FROM list written as 'its file' AS name (the tables' names, not their columns' or aliases')."""
    out, in_from, stack = [], False, []
    toks = re.findall(r"'(?:[^']|'')*'|\w+|\s+|[^\w\s]", q)
    words = [i for i, t in enumerate(toks) if not t.isspace()]
    nxt = dict(zip(words, words[1:]))
    for i, t in enumerate(toks):
        up = t.upper()
        if t == "(":
            stack.append(in_from)
            in_from = False
        elif t == ")":
            in_from = stack.pop()
        elif up in ("FROM", "JOIN"):
            in_from = not (up == "FROM" and stack and _extract(toks, i))
        elif up in ("WHERE", "GROUP", "ORDER", "HAVING", "LIMIT", "ON", "SELECT", "UNION"):
            in_from = False
        elif in_from and t in paths:
            after = toks[nxt[i]] if i in nxt else ";"
            named = after.upper() == "AS" or (re.match(r"\w", after) and after.upper() not in
                                              ("WHERE", "GROUP", "ORDER", "HAVING", "LIMIT", "ON", "JOIN", "LEFT", "INNER", "UNION"))
            t = f"'{paths[t]}'" + ("" if named else f" AS {t}")
        out.append(t)
    return "".join(out)


def _extract(toks, i):
    """Whether the FROM at `i` is EXTRACT(year FROM x) or SUBSTRING(x FROM 1): no SELECT since its parenthesis opened."""
    level = 0
    for t in reversed(toks[:i]):
        level += (t == ")") - (t == "(")
        if level < 0:
            return True
        if level == 0 and t.upper() == "SELECT":
            return False
    return False
