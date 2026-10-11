# Clean report v2 (V2.3)

Out-of-fold probe rows: 26,632 (5 folds; typed_decisions excluded). Cleanlab `find_label_issues(filter_by="prune_by_noise_rate")` per source on the full-label matrix.
Relabel selection: 8,000 rows (quota 8,000, per-source cap 50%, coverage floor {'go_emotions': 3, 'amazon_reviews': 5}).

| source | rows | OOF acc | Kev disputed | Cleanlab flagged | selected |
|---|---|---|---|---|---|
| aegis | 2,597 | 0.776 | 0.175 | 0.133 | 609 |
| amazon_reviews | 3,598 | 0.509 | 0.442 | 0.419 | 1,799 |
| banking77 | 2,648 | 0.786 | 0.146 | 0.074 | 589 |
| boolq | 3,129 | 0.653 | 0.096 | 0.284 | 1,097 |
| cfpb | 1,809 | 0.677 | 0.204 | 0.199 | 585 |
| clinc150 | 2,233 | 0.761 | 0.209 | 0.126 | 672 |
| dbpedia14 | 1,801 | 0.972 | 0.012 | 0.004 | 45 |
| go_emotions | 1,791 | 0.506 | 0.675 | 0.381 | 895 |
| jailbreak | 860 | 0.965 | 0.072 | 0.005 | 30 |
| massive | 2,223 | 0.758 | 0.284 | 0.094 | 687 |
| prompt_injections | 324 | 0.858 | 0.259 | 0.009 | 47 |
| snli | 3,619 | 0.741 | 0.131 | 0.191 | 945 |
| **all** | 26,632 | 0.714 | | 0.194 | 8,000 |

Selection reasons (a row can have several): oof_wrong 7,371, confused_pair 5,717, cleanlab 5,175, low_margin 4,389, kev_disputed 4,301, coverage 107

## Top confused (gold → OOF prediction) pairs

- aegis: true → false (305); false → true (278)
- amazon_reviews: 2 → 1 (245); 0 → 1 (228); 3 → 4 (198); 4 → 3 (176); 2 → 3 (155)
- banking77: card_delivery_estimate → card_arrival (11); beneficiary_not_allowed → failed_transfer (11); pending_top_up → top_up_failed (10); transfer_not_received_by_recipient → balance_not_updated_after_bank_transfer (8); supported_cards_and_currencies → fiat_currency_support (8)
- boolq: false → true (679); true → false (408)
- cfpb: debt_collection → credit_reporting (48); money_transfer_or_virtual_currency → checking_or_savings_account (35); checking_or_savings_account → money_transfer_or_virtual_currency (29); payday_title_or_personal_loan → vehicle_loan_or_lease (28); credit_reporting → debt_collection (25)
- clinc150: what_can_i_ask_you → oos (10); schedule_meeting → meeting_schedule (8); food_last → oos (8); smart_home → oos (7); ingredient_substitution → yes (6)
- dbpedia14: Building → EducationalInstitution (4); Company → Building (3); Film → WrittenWork (3); Athlete → Artist (3); EducationalInstitution → Company (3)
- go_emotions: approval → neutral (61); curiosity → neutral (40); disapproval → neutral (35); admiration → neutral (34); confusion → neutral (32)
- jailbreak: true → false (23); false → true (7)
- massive: general_quirky → qa_factoid (14); news_query → general_quirky (11); calendar_set → calendar_query (11); cooking_recipe → cooking_query (11); qa_factoid → general_quirky (10)
- prompt_injections: true → false (44); false → true (2)
- snli: contradiction → neutral (300); entailment → neutral (204); neutral → contradiction (182); neutral → entailment (136); contradiction → entailment (66)

## Manual spot check

50 random Cleanlab-flagged rows with text are in `data/mayaz_v2_work/spot_check.jsonl` (private data folder). Manual verdict on the first 24: about 5 are clear or likely gold
errors (e.g. "hi i will need my coffee brewed at seven am today" labelled general_quirky, not iot_coffee); most
are student errors (e.g. "couldn't put it down!" really is Very satisfied; "include smooth operator by sade in my
playlist" really is update_playlist). Cleanlab flags alone are not reliable at this student accuracy, so a row is
pruned only when Cleanlab, both teachers and the open-weight judge agree (rule R4); everything else is reweighted
or kept.
