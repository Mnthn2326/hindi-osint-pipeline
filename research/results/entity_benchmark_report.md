# Hindi News Entity Extraction & Resolution Benchmark Report

- **Gold Dataset:** 28 real Hindi/code-mixed articles (141 gold mentions), `entity_dict.json` size = 200 canonical entities

## 1. Live System Comparison

| System | Micro P | Micro R | Micro F1 | Macro-F1 (Types) | PER F1 | ORG F1 | LOC F1 | DOMAIN F1 | Resolution Acc | OOV Cov | Wrong Canon |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dict_unguarded` | 0.8028 | 0.4711 | 0.5938 | 0.5229 | 0.0000 | 0.6471 | 0.6667 | 0.7778 | 0.9048 | 0.0000 | 1 |
| `dict_only` | 0.8261 | 0.4711 | 0.6000 | 0.5343 | 0.0000 | 0.6471 | 0.6667 | 0.8235 | 0.9048 | 0.0000 | 1 |

## 2. Deterministic Resolution & Hybrid Layer Diagnostic (Gold PER/ORG/LOC Spans — Not Live Model Weights)

| Diagnostic Mode | Micro P | Micro R | Micro F1 | Macro-F1 (Types) | PER F1 | ORG F1 | LOC F1 | DOMAIN F1 | Resolution Acc | OOV Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `resolution_diag_per_org_loc_only` | 0.9340 | 0.8182 | 0.8722 | 0.7125 | 0.9796 | 0.8837 | 0.9867 | 0.0000 | 0.6984 | 0.9483 |
| `resolution_diag_hybrid` | 0.8760 | 0.9339 | 0.9040 | 0.9009 | 0.9796 | 0.8636 | 0.9367 | 0.8235 | 0.9206 | 0.9483 |

## 3. Difficult Slice Recall Breakdown

| System / Diagnostic | ambiguous_alias | short_entity | hindi_translit | code_mixed | oov_unseen | canon_mismatch |
|---|---:|---:|---:|---:|---:|---:|
| `dict_unguarded` | 1.0000 | 0.7812 | 0.4872 | 0.4950 | 0.0000 | 0.3000 |
| `dict_only` | 1.0000 | 0.7812 | 0.4872 | 0.4950 | 0.0000 | 0.3000 |
| `resolution_diag_per_org_loc_only` | 0.4286 | 0.8750 | 0.8205 | 0.7822 | 0.9483 | 0.2000 |
| `resolution_diag_hybrid` | 1.0000 | 1.0000 | 0.8974 | 0.9208 | 0.9483 | 0.5000 |

## 4. Error Categories

- **`dict_unguarded`**: `{"fn_oov_unseen": 58, "fp_spurious_other": 11, "fp_ambiguous_word_trap": 2, "fn_surface_variation_or_translit": 4, "fn_other_missed": 2, "fp_canonical_mismatch": 1}`
  - `fn_oov_unseen` sample: `[{"short_id": "c2710138a3", "gold": "BBC Hindi", "surfaces": ["बीबीसी हिन्दी"]}, {"short_id": "c2710138a3", "gold": "Nitin Srivastava", "surfaces": ["नितिन श्रीवास्तव"]}]`
  - `fp_spurious_other` sample: `[{"short_id": "f304149638", "predicted": "USD/INR", "type": "DOMAIN"}, {"short_id": "339108459d", "predicted": "India", "type": "LOC"}]`
  - `fp_ambiguous_word_trap` sample: `[{"short_id": "f304149638", "predicted": "Gold", "type": "DOMAIN"}, {"short_id": "d9b6ad283e", "predicted": "Power Sector", "type": "DOMAIN"}]`
  - `fn_surface_variation_or_translit` sample: `[{"short_id": "33587ce5b8", "gold": "MCX", "surfaces": ["मल्टी कमोडिटी एक्सचेंज"]}, {"short_id": "d9b6ad283e", "gold": "Renewable Energy", "surfaces": ["रूफटॉप सोलर"]}]`
  - `fn_other_missed` sample: `[{"short_id": "67a857553b", "gold": "Yes Bank", "surfaces": ["YES बैंक"]}, {"short_id": "d7e306fa09", "gold": "INDIA Bloc", "surfaces": ["INDIA गठबंधन"]}]`
  - `fp_canonical_mismatch` sample: `[{"short_id": "437a046cd2", "predicted": "Tata Group", "type": "ORG"}]`
- **`dict_only`**: `{"fn_oov_unseen": 58, "fp_spurious_other": 11, "fn_surface_variation_or_translit": 4, "fn_other_missed": 2, "fp_canonical_mismatch": 1}`
  - `fn_oov_unseen` sample: `[{"short_id": "c2710138a3", "gold": "BBC Hindi", "surfaces": ["बीबीसी हिन्दी"]}, {"short_id": "c2710138a3", "gold": "Nitin Srivastava", "surfaces": ["नितिन श्रीवास्तव"]}]`
  - `fp_spurious_other` sample: `[{"short_id": "f304149638", "predicted": "USD/INR", "type": "DOMAIN"}, {"short_id": "339108459d", "predicted": "India", "type": "LOC"}]`
  - `fn_surface_variation_or_translit` sample: `[{"short_id": "33587ce5b8", "gold": "MCX", "surfaces": ["मल्टी कमोडिटी एक्सचेंज"]}, {"short_id": "d9b6ad283e", "gold": "Renewable Energy", "surfaces": ["रूफटॉप सोलर"]}]`
  - `fn_other_missed` sample: `[{"short_id": "67a857553b", "gold": "Yes Bank", "surfaces": ["YES बैंक"]}, {"short_id": "d7e306fa09", "gold": "INDIA Bloc", "surfaces": ["INDIA गठबंधन"]}]`
  - `fp_canonical_mismatch` sample: `[{"short_id": "437a046cd2", "predicted": "Tata Group", "type": "ORG"}]`
- **`resolution_diag_per_org_loc_only`**: `{"fn_other_missed": 10, "fn_surface_variation_or_translit": 9, "fp_spurious_other": 6, "fn_oov_unseen": 3, "fp_canonical_mismatch": 1}`
  - `fn_other_missed` sample: `[{"short_id": "756d84dc95", "gold": "Energy Sector", "surfaces": ["ऊर्जा"]}, {"short_id": "33587ce5b8", "gold": "Gold", "surfaces": ["सोना", "Gold"]}]`
  - `fn_surface_variation_or_translit` sample: `[{"short_id": "33587ce5b8", "gold": "MCX", "surfaces": ["मल्टी कमोडिटी एक्सचेंज"]}, {"short_id": "8a6391e23e", "gold": "Gold", "surfaces": ["Gold", "सोने"]}]`
  - `fp_spurious_other` sample: `[{"short_id": "33587ce5b8", "predicted": "मल्टी कमोडिटी एक्सचेंज", "type": "ORG"}, {"short_id": "c799fd0939", "predicted": "NCP", "type": "ORG"}]`
  - `fn_oov_unseen` sample: `[{"short_id": "fcf6fe90ab", "gold": "US Federal Reserve", "surfaces": ["अमेरिकी फेडरल रिजर्व"]}, {"short_id": "c799fd0939", "gold": "Sharad Pawar", "surfaces": ["शरद पवार"]}]`
  - `fp_canonical_mismatch` sample: `[{"short_id": "437a046cd2", "predicted": "Tata Group", "type": "ORG"}]`
- **`resolution_diag_hybrid`**: `{"fp_spurious_other": 15, "fn_surface_variation_or_translit": 3, "fn_oov_unseen": 3, "fn_other_missed": 2, "fp_canonical_mismatch": 1}`
  - `fp_spurious_other` sample: `[{"short_id": "f304149638", "predicted": "USD/INR", "type": "DOMAIN"}, {"short_id": "33587ce5b8", "predicted": "मल्टी कमोडिटी एक्सचेंज", "type": "ORG"}]`
  - `fn_surface_variation_or_translit` sample: `[{"short_id": "33587ce5b8", "gold": "MCX", "surfaces": ["मल्टी कमोडिटी एक्सचेंज"]}, {"short_id": "d9b6ad283e", "gold": "Renewable Energy", "surfaces": ["रूफटॉप सोलर"]}]`
  - `fn_oov_unseen` sample: `[{"short_id": "fcf6fe90ab", "gold": "US Federal Reserve", "surfaces": ["अमेरिकी फेडरल रिजर्व"]}, {"short_id": "c799fd0939", "gold": "Sharad Pawar", "surfaces": ["शरद पवार"]}]`
  - `fn_other_missed` sample: `[{"short_id": "67a857553b", "gold": "Yes Bank", "surfaces": ["YES बैंक"]}, {"short_id": "d7e306fa09", "gold": "INDIA Bloc", "surfaces": ["INDIA गठबंधन"]}]`
  - `fp_canonical_mismatch` sample: `[{"short_id": "437a046cd2", "predicted": "Tata Group", "type": "ORG"}]`

## 5. Skipped Neural Models (Environment Blockers)

- **`indicner`**: `ai4bharat/IndicNER: huggingface-hub>=0.19.3,<1.0 is required for a normal functioning of this module, but found huggingface-hub==1.33.0.
Try: `pip install transformers -U` or `pip install -e '.[dev]'` if you're working with git main`
- **`hindi_roberta_ner`**: `mirfan899/hindi-roberta-ner: huggingface-hub>=0.19.3,<1.0 is required for a normal functioning of this module, but found huggingface-hub==1.33.0.
Try: `pip install transformers -U` or `pip install -e '.[dev]'` if you're working with git main`

## 6. Generated Visualizations

- `research\results\entity_metrics_comparison.png`
- `research\results\entity_per_type_f1.png`
- `research\results\entity_hard_slices_recall.png`
