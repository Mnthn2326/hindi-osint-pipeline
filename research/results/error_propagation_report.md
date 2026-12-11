# End-to-End Upstream Error Propagation Report

> **Oracle Substitution Disclosure:** Conditions A through D substitute human-annotated oracle outputs for one or more upstream modules to isolate individual error contributions. Only Condition E reflects deployable end-to-end pipeline performance.

- **Evaluation Corpus:** 30 real Hindi/code-mixed news articles across 12 gold events and 24 `(event, entity)` consensus targets.
- **Standalone Component Performance:** Clustering (`ARI=0.7510`, `B3-F1=0.8936`, False Merges=12, False Splits=3) | Entities (`P=0.3679`, `R=0.7647`, `F1=0.4968`, OOV misses=10) | Impact (`Acc=0.2549`)

## 1. Conditions A–E End-to-End Consensus Comparison

| Condition | Clusters | Entities | Impacts | E2E Prec | E2E Rec | E2E F1 | Matched Acc | Matched Macro-F1 | Missing FN | Wrong Label | Spurious/Split FP | Trust MAE vs A |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_oracle_all` | Oracle | Oracle | Oracle | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 | 0 | 0.0000 |
| `A0_oracle_no_dedup` | Oracle | Oracle | Oracle (No Dedup) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 | 0 | 0.0000 |
| `B_pred_clusters` | Predicted | Oracle | Oracle | 0.8077 | 0.8750 | 0.8400 | 0.8750 | 0.8223 | 0 | 3 | 4 | 0.0273 |
| `C_pred_entities` | Oracle | Predicted | Oracle | 0.2432 | 0.7500 | 0.3673 | 0.9474 | 0.9556 | 5 | 1 | 55 | 0.0133 |
| `D_pred_impact` | Oracle | Oracle | Predicted | 0.2083 | 0.2083 | 0.2083 | 0.2083 | 0.1833 | 0 | 19 | 0 | 0.0435 |
| `E_full_predicted` | Predicted | Predicted | Predicted (Deployable) | 0.0735 | 0.2083 | 0.1087 | 0.2632 | 0.2374 | 5 | 14 | 51 | 0.0504 |

## 2. Error Source Attribution (F1 Drop Relative to Oracle A)

- **Entity Extraction & Resolution (A -> C):** `+0.6327` E2E F1 change
- **Impact Classification (A -> D):** `+0.7917` E2E F1 change
- **Event Clustering (A -> B):** `+0.1600` E2E F1 change
- **Syndication / Duplicate Detection (A - A0):** `+0.0000` E2E F1 change
- **Full Joint Pipeline Cascade (A -> E):** `+0.8913` E2E F1 change

## 3. Concrete Examples of Cascading Upstream Failures

- **`ev_nipah` / `Telangana`** (Gold: `negative`, `n=4`): Oracle A=`negative` | B(cluster)=`negative` | C(ent)=`negative` | D(imp)=`neutral` | **Deployable E=`neutral`** (merged_with=[]) — `तेलंगाना में निपाह वायरस से हड़कंप, 2 लोगों की मौत, दूषित ताड़ी है इस संक्रमण की वजह? Nipah Virus News: तेलंगाना के जगतियाल जिले में निपाह व`
- **`ev_nipah` / `Revanth Reddy`** (Gold: `negative`, `n=4`): Oracle A=`negative` | B(cluster)=`negative` | C(ent)=`missing_fn` | D(imp)=`mixed` | **Deployable E=`missing_fn`** (merged_with=[]) — `तेलंगाना में निपाह वायरस से हड़कंप, 2 लोगों की मौत, दूषित ताड़ी है इस संक्रमण की वजह? Nipah Virus News: तेलंगाना के जगतियाल जिले में निपाह व`
- **`ev_weather_dec` / `Monsoon and Rainfall`** (Gold: `negative`, `n=4`): Oracle A=`negative` | B(cluster)=`negative` | C(ent)=`negative` | D(imp)=`neutral` | **Deployable E=`neutral`** (merged_with=[]) — `कल का मौसम 9 दिसंबर: पहाड़ों पर बर्फबारी रुकी भी नहीं, एक और पश्चिमी विक्षोभ की दस्‍तक, 5 डिग्री तक लुढकेगा पार Kal Ka Mausam 9 December: एक`
- **`ev_akhilesh_rammandir` / `Samajwadi Party`** (Gold: `mixed`, `n=3`): Oracle A=`mixed` | B(cluster)=`positive` | C(ent)=`mixed` | D(imp)=`neutral` | **Deployable E=`neutral`** (merged_with=[]) — `मुलायम की 1990 वाली विरासत से 2027 के PDA तक, अखिलेश यादव ने क्यों चुनी राम मंदिर की चौखट? समझें 8 सियासी वजहें akhilesh yadav ram mandir vi`
- **`ev_akhilesh_rammandir` / `Akhilesh Yadav`** (Gold: `mixed`, `n=3`): Oracle A=`mixed` | B(cluster)=`positive` | C(ent)=`missing_fn` | D(imp)=`neutral` | **Deployable E=`missing_fn`** (merged_with=[]) — `मुलायम की 1990 वाली विरासत से 2027 के PDA तक, अखिलेश यादव ने क्यों चुनी राम मंदिर की चौखट? समझें 8 सियासी वजहें akhilesh yadav ram mandir vi`
- **`ev_vande_bharat` / `Indian Railways`** (Gold: `positive`, `n=3`): Oracle A=`positive` | B(cluster)=`positive` | C(ent)=`positive` | D(imp)=`neutral` | **Deployable E=`neutral`** (merged_with=[]) — `वंदे भारत एक्सप्रेस में अब खाना लेना जरूरी नहीं, रेलवे ने क्यों पलटा अपना फैसला? IRCTC की क्या दलील Vande Bharat Catering Policy: वंदे भारत `
- **`ev_vande_bharat` / `IRCTC`** (Gold: `positive`, `n=3`): Oracle A=`positive` | B(cluster)=`positive` | C(ent)=`missing_fn` | D(imp)=`neutral` | **Deployable E=`missing_fn`** (merged_with=[]) — `वंदे भारत एक्सप्रेस में अब खाना लेना जरूरी नहीं, रेलवे ने क्यों पलटा अपना फैसला? IRCTC की क्या दलील Vande Bharat Catering Policy: वंदे भारत `
- **`ev_cyber_raid` / `Amit Shah`** (Gold: `positive`, `n=3`): Oracle A=`positive` | B(cluster)=`positive` | C(ent)=`missing_fn` | D(imp)=`neutral` | **Deployable E=`missing_fn`** (merged_with=[]) — `साइबर अपराध पर बड़ा वार: 8 राज्यों में छापेमारी, 49 गिरफ्तार; अमित शाह ने लोगों को किया सतर्क केंद्रीय गृह मंत्री अमित शाह ने बताया कि भारती`
- **`ev_cyber_raid` / `India`** (Gold: `positive`, `n=3`): Oracle A=`positive` | B(cluster)=`positive` | C(ent)=`neutral` | D(imp)=`neutral` | **Deployable E=`neutral`** (merged_with=[]) — `साइबर अपराध पर बड़ा वार: 8 राज्यों में छापेमारी, 49 गिरफ्तार; अमित शाह ने लोगों को किया सतर्क केंद्रीय गृह मंत्री अमित शाह ने बताया कि भारती`
- **`ev_karnataka_anticonv` / `Bharatiya Janata Party`** (Gold: `negative`, `n=3`): Oracle A=`negative` | B(cluster)=`negative` | C(ent)=`negative` | D(imp)=`mixed` | **Deployable E=`mixed`** (merged_with=['ev_bihar_expressway', 'ev_fcra_jpc', 'ev_india_bloc_dec']) — `कर्नाटक विधानसभा से पास हुआ धर्मांतरण विरोधी कानून रद्द करने वाला बिल कर्नाटक की कांग्रेस सरकार ने 2022 में बीजेपी सरकार में बने धर्मांतरण व`

## 4. Generated Visualizations

- `research\results\error_propagation_conditions.png`
- `research\results\error_propagation_attribution.png`
