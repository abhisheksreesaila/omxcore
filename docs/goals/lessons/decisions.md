# Decisions
- D-01 · 14 notebooks (3 old, 11 new), one idea each, over 5 larger ones · the owner asked for "very small" and "10-15" · reversible: yes
- D-02 · lessons 4 onwards are independent of each other: any can be opened first · people arrive from a search or a video, not in order · reversible: yes
- D-03 · tiny made-up shop tables where the idea is SQL, real taxi rides where the idea is size or speed · a five-row answer can be checked by eye · reversible: yes
- D-04 · the race gives everyone money as whole cents, over DECIMAL (slow in pandas) and DOUBLE (kept off our GPU) · every tool works with the kind of number it is best at, and answers can be compared exactly · reversible: yes
- D-05 · notebooks keep their saved outputs when only the words change, over a new Colab run for each comma · the outputs come from the same code · reversible: yes
- D-06 · the CSV time stamp bug (F-305) is a ticket and a warning in two lessons, not a fix tonight · it changes a column's type for apps, so it needs a release of its own · reversible: yes
- D-07 · of the review of lessons 4 to 10, not taken: splitting lesson 8 (the taxi chart needs both `WITH` and a window) and lesson 9 (one page to copy from), and dropping Feather and ORC (the owner asked for every source Arrow reads) · more pages would each be thinner · reversible: yes
