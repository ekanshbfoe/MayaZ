# MayaZ dataset report (data/mayaz_v1)

## Gates

|  | value |
|---|---|
| items_total | 49585 |
| min_items_per_bucket | 4983 |
| min_calib_items_per_bucket | 265 |
| teacher_gold_disagreement | 0.2255 |
| truncated_at_512 | 940 |
| pass | True |

## Items per source and split

|  | train | calib | test |
|---|---|---|---|
| aegis | 2597 | 159 | 140 |
| amazon_reviews | 3598 | 214 | 186 |
| banking77 | 5296 | 348 | 314 |
| boolq | 3129 | 183 | 168 |
| cfpb | 3618 | 170 | 200 |
| clinc150 | 4466 | 256 | 274 |
| dbpedia14 | 3602 | 192 | 206 |
| go_emotions | 3582 | 214 | 190 |
| jailbreak | 860 | 53 | 45 |
| massive | 4446 | 272 | 248 |
| prompt_injections | 324 | 17 | 18 |
| snli | 3619 | 190 | 191 |
| typed_decisions | 5425 | 270 | 305 |

## Items per bucket

|  | 2 | 3-5 | 6-20 | 21+ |
|---|---|---|---|---|
| train | 17145 | 16065 | 6888 | 4464 |
| calib | 1017 | 874 | 382 | 265 |
| test | 948 | 883 | 400 | 254 |

## Items per type

|  | choice | score | noul |
|---|---|---|---|
| train | 30273 | 5768 | 8521 |
| calib | 1710 | 322 | 506 |
| test | 1711 | 308 | 466 |

## Teacher agreement per source

|  | rows | missing_teacher | disputed | disputed_rate |
|---|---|---|---|---|
| aegis | 2896 | 0 | 496 | 0.171 |
| amazon_reviews | 3998 | 0 | 1754 | 0.439 |
| banking77 | 2979 | 0 | 429 | 0.144 |
| boolq | 3480 | 0 | 334 | 0.096 |
| cfpb | 1994 | 0 | 401 | 0.201 |
| clinc150 | 2498 | 0 | 520 | 0.208 |
| dbpedia14 | 2000 | 0 | 25 | 0.013 |
| go_emotions | 1993 | 0 | 1340 | 0.672 |
| jailbreak | 958 | 0 | 66 | 0.069 |
| massive | 2483 | 0 | 698 | 0.281 |
| prompt_injections | 359 | 0 | 93 | 0.259 |
| snli | 4000 | 0 | 528 | 0.132 |
| typed_decisions | 6000 | 0 | 0 | 0.0 |

## Distribution checks

- Label source: {'teacher': 33488, 'teacher_gold_mix': 10097, 'gold_soft': 6000}
- Normalised target entropy histogram (tenths): {0: 11830, 1: 4485, 2: 3404, 3: 3704, 4: 5846, 5: 6373, 6: 5098, 7: 3643, 8: 2335, 9: 2867}
- Mean normalised gold position: 0.499 (0.5 = uniform)
- Gold option is the uniquely longest: 0.288
- Rendered tokens: p50 96, p95 373, max 2457; over 512: 940
