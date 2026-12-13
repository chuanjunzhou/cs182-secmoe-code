=== 1. accuracy (the last number in the response is the answer), with 95% Wilson intervals
  base: 138 of 200 = 69.0% (62.3 to 75.0); strict match 137 = 68.5%; lm-eval reports 69.00% ± 3.28 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 3; with a code block 0; longest response 2039 characters; 44 s
  routed: 142 of 200 = 71.0% (64.4 to 76.8); strict match 142 = 71.0%; lm-eval reports 71.00% ± 3.22 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 3; with a code block 0; longest response 1843 characters; 41 s
  oldexpert: 140 of 200 = 70.0% (63.3 to 75.9); strict match 138 = 69.0%; lm-eval reports 70.00% ± 3.25 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 4; with a code block 0; longest response 1604 characters; 81 s
  router: 140 of 200 = 70.0% (63.3 to 75.9); strict match 139 = 69.5%; lm-eval reports 70.00% ± 3.25 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 1; with a code block 0; longest response 1430 characters; 68 s
  lora64: 136 of 200 = 68.0% (61.2 to 74.1); strict match 136 = 68.0%; lm-eval reports 68.00% ± 3.31 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 2; with a code block 0; longest response 1867 characters; 69 s
  lora11: 132 of 200 = 66.0% (59.2 to 72.2); strict match 132 = 66.0%; lm-eval reports 66.00% ± 3.36 on 200
      checks: problem numbers 0 to 199, 200 distinct; empty responses 0; no number found 0; without 'The answer is' 2; with a code block 0; longest response 1772 characters; 69 s
  problems all systems have: 200; same target for every system: True; same prompt for every system: True
  right in every system: 108 of 200 (54.0%)
  right in at least one: 174 of 200 (87.0%)
=== 2. paired differences on the same problems, in percentage points, with 95% intervals
  flexible-extract
    routed minus base: +2.00 (-4.03 to +8.03); routed only 21, base only 17, same 162 of 200; sign test p = 0.627
    oldexpert minus base: +1.00 (-3.16 to +5.16); oldexpert only 10, base only 8, same 182 of 200; sign test p = 0.815
    router minus base: +1.00 (-4.88 to +6.88); router only 19, base only 17, same 164 of 200; sign test p = 0.868
    lora64 minus base: -1.00 (-6.00 to +4.00); lora64 only 12, base only 14, same 174 of 200; sign test p = 0.845
    lora11 minus base: -3.00 (-7.98 to +1.98); lora11 only 10, base only 16, same 174 of 200; sign test p = 0.327
    routed minus oldexpert: +1.00 (-5.04 to +7.04); routed only 20, oldexpert only 18, same 162 of 200; sign test p = 0.871
    routed minus router: +1.00 (-4.54 to +6.54); routed only 17, router only 15, same 168 of 200; sign test p = 0.860
    routed minus lora64: +3.00 (-2.87 to +8.87); routed only 21, lora64 only 15, same 164 of 200; sign test p = 0.405
    routed minus lora11: +5.00 (-0.67 to +10.67); routed only 22, lora11 only 12, same 166 of 200; sign test p = 0.121
    oldexpert minus router: +0.00 (-5.37 to +5.37); oldexpert only 15, router only 15, same 170 of 200; sign test p = 1.000
    oldexpert minus lora64: +2.00 (-3.36 to +7.36); oldexpert only 17, lora64 only 13, same 170 of 200; sign test p = 0.585
    oldexpert minus lora11: +4.00 (-1.16 to +9.16); oldexpert only 18, lora11 only 10, same 172 of 200; sign test p = 0.185
    router minus lora64: +2.00 (-3.54 to +7.54); router only 18, lora64 only 14, same 168 of 200; sign test p = 0.597
    router minus lora11: +4.00 (-1.34 to +9.34); router only 19, lora11 only 11, same 170 of 200; sign test p = 0.200
    lora64 minus lora11: +2.00 (-1.91 to +5.91); lora64 only 10, lora11 only 6, same 184 of 200; sign test p = 0.454
  strict-match
    routed minus base: +2.50 (-3.61 to +8.61); routed only 22, base only 17, same 161 of 200; sign test p = 0.522
    oldexpert minus base: +0.50 (-3.54 to +4.54); oldexpert only 9, base only 8, same 183 of 200; sign test p = 1.000
    router minus base: +1.00 (-4.88 to +6.88); router only 19, base only 17, same 164 of 200; sign test p = 0.868
    lora64 minus base: -0.50 (-5.40 to +4.40); lora64 only 12, base only 13, same 175 of 200; sign test p = 1.000
    lora11 minus base: -2.50 (-7.39 to +2.39); lora11 only 10, base only 15, same 175 of 200; sign test p = 0.424
    routed minus oldexpert: +2.00 (-4.19 to +8.19); routed only 22, oldexpert only 18, same 160 of 200; sign test p = 0.636
    routed minus router: +1.50 (-3.95 to +6.95); routed only 17, router only 14, same 169 of 200; sign test p = 0.720
    routed minus lora64: +3.00 (-2.87 to +8.87); routed only 21, lora64 only 15, same 164 of 200; sign test p = 0.405
    routed minus lora11: +5.00 (-0.67 to +10.67); routed only 22, lora11 only 12, same 166 of 200; sign test p = 0.121
    oldexpert minus router: -0.50 (-5.78 to +4.78); oldexpert only 14, router only 15, same 171 of 200; sign test p = 1.000
    oldexpert minus lora64: +1.00 (-4.18 to +6.18); oldexpert only 15, lora64 only 13, same 172 of 200; sign test p = 0.851
    oldexpert minus lora11: +3.00 (-1.98 to +7.98); oldexpert only 16, lora11 only 10, same 174 of 200; sign test p = 0.327
    router minus lora64: +1.50 (-4.13 to +7.13); router only 18, lora64 only 15, same 167 of 200; sign test p = 0.728
    router minus lora11: +3.50 (-1.93 to +8.93); router only 19, lora11 only 12, same 169 of 200; sign test p = 0.281
    lora64 minus lora11: +2.00 (-1.91 to +5.91); lora64 only 10, lora11 only 6, same 184 of 200; sign test p = 0.454
=== 3. how alike two systems answer: the same response word for word, and the same right or wrong
  base and routed: same response 19 of 200 (9.5%); same right or wrong 162 (81.0%)
  base and oldexpert: same response 66 of 200 (33.0%); same right or wrong 182 (91.0%)
  base and router: same response 13 of 200 (6.5%); same right or wrong 164 (82.0%)
  base and lora64: same response 30 of 200 (15.0%); same right or wrong 174 (87.0%)
  base and lora11: same response 23 of 200 (11.5%); same right or wrong 174 (87.0%)
  routed and oldexpert: same response 16 of 200 (8.0%); same right or wrong 162 (81.0%)
  routed and router: same response 25 of 200 (12.5%); same right or wrong 168 (84.0%)
  routed and lora64: same response 21 of 200 (10.5%); same right or wrong 164 (82.0%)
  routed and lora11: same response 21 of 200 (10.5%); same right or wrong 166 (83.0%)
  oldexpert and router: same response 18 of 200 (9.0%); same right or wrong 170 (85.0%)
  oldexpert and lora64: same response 30 of 200 (15.0%); same right or wrong 170 (85.0%)
  oldexpert and lora11: same response 27 of 200 (13.5%); same right or wrong 172 (86.0%)
  router and lora64: same response 27 of 200 (13.5%); same right or wrong 168 (84.0%)
  router and lora11: same response 25 of 200 (12.5%); same right or wrong 170 (85.0%)
  lora64 and lora11: same response 89 of 200 (44.5%); same right or wrong 184 (92.0%)
