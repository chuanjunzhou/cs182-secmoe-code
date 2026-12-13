=== 1. accuracy (the last number in the response is the answer), with 95% Wilson intervals
  base: 138 of 200 = 69.0% (62.3 to 75.0); strict match 137 = 68.5%; lm-eval reports 69.00% ± 3.28 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 3; with a code block 0; longest response 2039 characters; 44 s
  routed: 142 of 200 = 71.0% (64.4 to 76.8); strict match 142 = 71.0%; lm-eval reports 71.00% ± 3.22 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 3; with a code block 0; longest response 1843 characters; 41 s
  opd: 139 of 200 = 69.5% (62.8 to 75.5); strict match 138 = 69.0%; lm-eval reports 69.50% ± 3.26 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 5; with a code block 0; longest response 1725 characters; 77 s
  lora64: 136 of 200 = 68.0% (61.2 to 74.1); strict match 136 = 68.0%; lm-eval reports 68.00% ± 3.31 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 2; with a code block 0; longest response 1867 characters; 69 s
  lora11: 132 of 200 = 66.0% (59.2 to 72.2); strict match 132 = 66.0%; lm-eval reports 66.00% ± 3.36 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 2; with a code block 0; longest response 1772 characters; 69 s
  problems all systems have: 200; same target for every system: True; same prompt for every system: True
  right in every system: 110 of 200 (55.0%)
  right in at least one: 169 of 200 (84.5%)
=== 2. paired differences on the same problems, in percentage points, with 95% intervals
  flexible-extract
    routed minus base: +2.00 (-4.03 to +8.03); routed only 21, base only 17, same 162 of 200; sign test p = 0.627
    opd minus base: +0.50 (-4.40 to +5.40); opd only 13, base only 12, same 175 of 200; sign test p = 1.000
    lora64 minus base: -1.00 (-6.00 to +4.00); lora64 only 12, base only 14, same 174 of 200; sign test p = 0.845
    lora11 minus base: -3.00 (-7.98 to +1.98); lora11 only 10, base only 16, same 174 of 200; sign test p = 0.327
    routed minus opd: +1.50 (-3.77 to +6.77); routed only 16, opd only 13, same 171 of 200; sign test p = 0.711
    routed minus lora64: +3.00 (-2.87 to +8.87); routed only 21, lora64 only 15, same 164 of 200; sign test p = 0.405
    routed minus lora11: +5.00 (-0.67 to +10.67); routed only 22, lora11 only 12, same 166 of 200; sign test p = 0.121
    opd minus lora64: +1.50 (-3.77 to +6.77); opd only 16, lora64 only 13, same 171 of 200; sign test p = 0.711
    opd minus lora11: +3.50 (-1.57 to +8.57); opd only 17, lora11 only 10, same 173 of 200; sign test p = 0.248
    lora64 minus lora11: +2.00 (-1.91 to +5.91); lora64 only 10, lora11 only 6, same 184 of 200; sign test p = 0.454
  strict-match
    routed minus base: +2.50 (-3.61 to +8.61); routed only 22, base only 17, same 161 of 200; sign test p = 0.522
    opd minus base: +0.50 (-4.20 to +5.20); opd only 12, base only 11, same 177 of 200; sign test p = 1.000
    lora64 minus base: -0.50 (-5.40 to +4.40); lora64 only 12, base only 13, same 175 of 200; sign test p = 1.000
    lora11 minus base: -2.50 (-7.39 to +2.39); lora11 only 10, base only 15, same 175 of 200; sign test p = 0.424
    routed minus opd: +2.00 (-3.36 to +7.36); routed only 17, opd only 13, same 170 of 200; sign test p = 0.585
    routed minus lora64: +3.00 (-2.87 to +8.87); routed only 21, lora64 only 15, same 164 of 200; sign test p = 0.405
    routed minus lora11: +5.00 (-0.67 to +10.67); routed only 22, lora11 only 12, same 166 of 200; sign test p = 0.121
    opd minus lora64: +1.00 (-4.37 to +6.37); opd only 16, lora64 only 14, same 170 of 200; sign test p = 0.856
    opd minus lora11: +3.00 (-1.98 to +7.98); opd only 16, lora11 only 10, same 174 of 200; sign test p = 0.327
    lora64 minus lora11: +2.00 (-1.91 to +5.91); lora64 only 10, lora11 only 6, same 184 of 200; sign test p = 0.454
=== 3. how alike two systems answer: the same response word for word, and the same right or wrong
  base and routed: same response 19 of 200 (9.5%); same right or wrong 162 (81.0%)
  base and opd: same response 44 of 200 (22.0%); same right or wrong 175 (87.5%)
  base and lora64: same response 30 of 200 (15.0%); same right or wrong 174 (87.0%)
  base and lora11: same response 23 of 200 (11.5%); same right or wrong 174 (87.0%)
  routed and opd: same response 25 of 200 (12.5%); same right or wrong 171 (85.5%)
  routed and lora64: same response 21 of 200 (10.5%); same right or wrong 164 (82.0%)
  routed and lora11: same response 21 of 200 (10.5%); same right or wrong 166 (83.0%)
  opd and lora64: same response 21 of 200 (10.5%); same right or wrong 171 (85.5%)
  opd and lora11: same response 22 of 200 (11.0%); same right or wrong 173 (86.5%)
  lora64 and lora11: same response 89 of 200 (44.5%); same right or wrong 184 (92.0%)
