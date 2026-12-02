#!/usr/bin/env python3
"""Python's re.fullmatch over every short string, for tests/test_regex_gbnf.c.

  tools/regex_lang_ref.py > tests/assets/regex_lang/fullmatch.txt

For each pattern below, every string over its alphabet up to its length (shorter strings
first, then in the alphabet's order, as itertools.product gives them) is matched whole with
re.fullmatch, and the results go out as one bit per string (bit i of byte i // 8 is string i,
low bit first), in hex. A line is: the alphabet's code points (hex, comma separated), the
longest length, the bits, and the pattern, tab separated; the pattern is the rest of the line.
test_regex_gbnf runs each pattern through regex_to_gbnf and the grammar engine and needs the
same answer for every string (ROADMAP 3.23: the converter's language is the regex's).
"""
import itertools
import re
import sys

# (pattern, alphabet, longest length). The alphabets hold the pattern's characters and one
# it does not use, so a string the pattern refuses is in each enumeration.
#
# Python's backtracking takes exponential time on (.?){1000}, (.?){100}x and 64 a? in a row
# against strings they refuse, so for those the reference is an equal pattern Python decides
# at once (REF_AS): (.?){n} is .{0,n} (each copy one character or none), and three copies of
# 64 a? are a{0,192}.
A64 = "(" + "a?" * 64 + "){0,3}b"
REF_AS = {"(.?){1000}": ".{0,1000}", "(.?){100}x": ".{0,100}x", A64: "a{0,192}b"}

CASES = [
    # Repeats of items that can match nothing: the shapes of the empty-free rewrite.
    ("(a*)*", "ab", 8), ("(a?)+", "ab", 8), ("(a|)*", "ab", 8), ("(|a)+", "ab", 8),
    ("(a*)+b", "ab", 8), ("(?:a*b*)*", "abc", 7), ("(a{0,3})*", "ab", 8), ("((a*)*)*", "ab", 8),
    ("(a*){2,}", "ab", 8), ("(a*){3}", "ab", 8), ("()*", "a", 6), ("()+", "a", 6), ("(|)*", "a", 6),
    ("(a*)?", "ab", 8), ("(a?){5}", "ab", 8), ("(a?){2,4}", "ab", 8), ("(a?){0,3}b", "ab", 8),
    ("(a|b?)*c", "abc", 7), ("(a?b?)*c", "abc", 7), ("((a|)b?)*", "abc", 7),
    ("(a*b?|c)*", "abcd", 6), ("((a?)(b?))+", "abc", 7), ("(a?b|c?)*d", "abcd", 6),
    ("(?:(?:a|)(?:b|))*", "abc", 7), ("(a{0,2}b{0,1}){2,3}", "abc", 7), ("(a?){3,5}", "ab", 8),
    ("(a*|b)*", "abc", 7), ("((a|b?)c?){2}", "abcd", 6), ("(a?)*b?(c?)*", "abcd", 6),
    ("(x?y*)+z", "xyzw", 6), ("(a?b?c?){2}", "abcd", 6), ("((a?){2}b?){2}", "abc", 7),
    ("(a(b?)|c*)*", "abcd", 6), ("(?:a?|b)+c?", "abcd", 6),
    # The review's and the ROADMAP's: a long bound on a nullable item.
    ("(.?){1000}", "a\n", 8), ("(.?){5}", "ab\n", 7), ("(.?){0,1000}", "a\n", 8),
    ("(.?){100}x", "ax\n", 7),
    # Many nullable items in a row (review w8-api8-2, F3): an empty-free copy that wrote one
    # suffix per item made this too ambiguous at 5 characters.
    (A64, "ab", 8),
    # Ordinary patterns (tests/test_regex_gbnf.c regex_matches), at short lengths.
    ("abc", "abcd", 5), ("^a|b$", "abc", 6), ("\\d+(\\.\\d+)?", "1.x", 7),
    ("(?:yes|no)!?", "yeson!", 4),
    ("[^a-c]x", "adx", 6), ("a.c", "ac\n\u00e9", 6), ("colou?r", "colur", 7), ("x{2,}", "xy", 8),
    ("x{0,2}y", "xy", 8), ("[\\d.]+", "1.a", 7), ("\\s?\\S", " x\t", 7), ("a{,2}b{,}", "abc", 7),
    ("[a\\-z]", "a-zm", 5), ("(ab|a)(bc|c)?", "abc", 7), ("(a|ab)(c|bcd)", "abcd", 6),
]


def bits(pattern, alphabet, n):
    out = bytearray()
    k = 0
    # The converter's \d \w \s are ASCII (sampling/regex_gbnf.h), as re.ASCII's.
    rx = re.compile(REF_AS.get(pattern, pattern), re.ASCII)
    for length in range(n + 1):
        for chars in itertools.product(alphabet, repeat=length):
            if k % 8 == 0:
                out.append(0)
            if rx.fullmatch("".join(chars)):
                out[-1] |= 1 << (k % 8)
            k += 1
    return out.hex()


def main():
    for pattern, alphabet, n in CASES:
        cps = ",".join("%x" % ord(c) for c in alphabet)
        sys.stdout.write("%s\t%d\t%s\t%s\n" % (cps, n, bits(pattern, alphabet, n), pattern))


if __name__ == "__main__":
    main()
