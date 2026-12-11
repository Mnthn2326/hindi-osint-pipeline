# Hindi News Event Clustering Benchmark Report

- **Dataset:** 74 real annotated Hindi/code-mixed articles across 25 gold events
- **Leak-Free Split:** Dev = 28 articles (10 events) | Test = 46 articles (15 events), zero event overlap
- **Dev-Tuned Hyperparameters:** `{"tfidf__agglomerative_threshold": 0.85, "tfidf__incremental_threshold": 0.2}`

## 1. Comparative Results (Held-Out Test Split)

| Method | ARI | NMI | B3-P | B3-R | B3-F1 | Purity | False Merges | False Splits | Clusters (Pred/Gold) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `tfidf__umap_hdbscan` | 0.5039 | 0.7670 | 0.5142 | 1.0000 | 0.6792 | 0.6304 | 145 | 0 | 5/15 |
| `tfidf__agglomerative_unbounded` | 0.7543 | 0.9036 | 0.8202 | 0.9087 | 0.8622 | 0.8696 | 31 | 15 | 12/15 |
| `tfidf__agglomerative_adaptive` | 0.7543 | 0.9036 | 0.8202 | 0.9087 | 0.8622 | 0.8696 | 31 | 15 | 12/15 |
| `tfidf__incremental_repo_0.78` | 0.0000 | 0.7731 | 1.0000 | 0.3261 | 0.4918 | 1.0000 | 0 | 96 | 46/15 |
| `tfidf__incremental_unbounded` | 0.8635 | 0.9427 | 0.9174 | 0.9087 | 0.9130 | 0.9348 | 8 | 15 | 14/15 |
| `tfidf__incremental_fixed_72h` | 0.8635 | 0.9427 | 0.9174 | 0.9087 | 0.9130 | 0.9348 | 8 | 15 | 14/15 |
| `tfidf__incremental_fixed_168h` | 0.8635 | 0.9427 | 0.9174 | 0.9087 | 0.9130 | 0.9348 | 8 | 15 | 14/15 |
| `tfidf__incremental_adaptive` | 0.8635 | 0.9427 | 0.9174 | 0.9087 | 0.9130 | 0.9348 | 8 | 15 | 14/15 |

## 2. Temporal Constraints & Recurring Events (Full 74-Article Corpus)

| Temporal Mode | ARI | NMI | B3-F1 | Purity | False Merges | False Splits | Recurring False Merges |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unbounded` | 0.9022 | 0.9638 | 0.9309 | 0.9324 | 10 | 15 | 0/3 |
| `fixed_72h` | 0.9022 | 0.9638 | 0.9309 | 0.9324 | 10 | 15 | 0/3 |
| `fixed_168h` | 0.9022 | 0.9638 | 0.9309 | 0.9324 | 10 | 15 | 0/3 |
| `adaptive` | 0.9022 | 0.9638 | 0.9309 | 0.9324 | 10 | 15 | 0/3 |

## 3. Event Size Breakdown (`tfidf__incremental_unbounded`)

| Event Size Bucket | Articles | B3 Precision | B3 Recall | B3 F1 |
|---|---:|---:|---:|---:|
| `singleton (1)` | 9 | 0.5833 | 1.0000 | 0.7368 |
| `small (2-3)` | 20 | 0.9250 | 1.0000 | 0.9610 |
| `medium (4-5)` | 21 | 1.0000 | 0.8857 | 0.9394 |
| `large (6+)` | 24 | 0.9688 | 0.9250 | 0.9464 |

## 4. Skipped Encoders (Environment Blockers)

- **`hindi_sbert`**: `l3cube-pune/hindi-sentence-bert-nli: huggingface-hub>=0.19.3,<1.0 is required for a normal functioning of this module, but found huggingface-hub==1.33.0.
Try: `pip install transformers -U` or `pip install -e '.[dev]'` if you're working with git main`
- **`multilingual_sbert`**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2: huggingface-hub>=0.19.3,<1.0 is required for a normal functioning of this module, but found huggingface-hub==1.33.0.
Try: `pip install transformers -U` or `pip install -e '.[dev]'` if you're working with git main`

## 5. Error Analysis (Sample False Merges & Splits)

### Best Method (`tfidf__incremental_unbounded`)
- False merge examples: 5
  - `ev_karnataka_anticonv` vs `ev_fcra_jpc` (aajtak.in / abplive.com): `कर्नाटक विधानसभा से पास हुआ धर्मांतरण विरोधी कानून रद्द करने वाला बिल कर्नाटक की कांग्रेस सरकार ने 2` || `FCRA बिल पर JPC मीटिंग की इनसाइड स्टोरी: DMK सांसद ने लिखा पत्र, कांग्रेस-सपा भी सहमत विदेशी चंदे से`
  - `ev_karnataka_anticonv` vs `ev_india_bloc_dec` (aajtak.in / prabhasakshi.com): `कर्नाटक विधानसभा से पास हुआ धर्मांतरण विरोधी कानून रद्द करने वाला बिल कर्नाटक की कांग्रेस सरकार ने 2` || `INDIA bloc में केवल मजबूत वैचारिक दलों की जरूरत, CWC बैठक में बोली Congress कांग्रेस ने परिसीमन विधे`
  - `ev_karnataka_anticonv` vs `ev_fcra_jpc` (prabhasakshi.com / abplive.com): `Karnataka Assembly में भारी हंगामे के बीच Anti-Conversion Law निरस्त करने का बिल पारित कर्नाटक विधान` || `FCRA बिल पर JPC मीटिंग की इनसाइड स्टोरी: DMK सांसद ने लिखा पत्र, कांग्रेस-सपा भी सहमत विदेशी चंदे से`
  - `ev_karnataka_anticonv` vs `ev_india_bloc_dec` (prabhasakshi.com / prabhasakshi.com): `Karnataka Assembly में भारी हंगामे के बीच Anti-Conversion Law निरस्त करने का बिल पारित कर्नाटक विधान` || `INDIA bloc में केवल मजबूत वैचारिक दलों की जरूरत, CWC बैठक में बोली Congress कांग्रेस ने परिसीमन विधे`
  - `ev_karnataka_anticonv` vs `ev_fcra_jpc` (abplive.com / abplive.com): `कर्नाटक में धर्मांतरण विरोधी कानून होगा खत्म! विधानसभा में बिल पेश, BJP हमलावर कर्नाटक की कांग्रेस स` || `FCRA बिल पर JPC मीटिंग की इनसाइड स्टोरी: DMK सांसद ने लिखा पत्र, कांग्रेस-सपा भी सहमत विदेशी चंदे से`
- False split examples: 5
  - `ev_modi_tour` (news18.com / aajtak.in): `धमकियों के बीच PM मोदी जाएंगे कनाडा; विदेश मंत्रालय ने कहा- मेजबान देश को उठानी होगी सुरक्षा की जिम्` || `Black & White with Anjana Om Kashyap LIVE: Pm Modi Foreign Tour | India | Pakistan | Russia | Israel`
  - `ev_modi_tour` (news18.com / aajtak.in): `4 देश, 8 दिन और 27 यूरोपीय नेताओं से महामंथन: आज से शुरू हो रहा PM मोदी का सबसे बड़ा कूटनीतिक मिशन P` || `Black & White with Anjana Om Kashyap LIVE: Pm Modi Foreign Tour | India | Pakistan | Russia | Israel`
  - `ev_modi_tour` (bbc.com / aajtak.in): `पीएम मोदी की टोरंटो रैली में कनाडा के प्रधानमंत्री मार्क कार्नी नहीं होंगे शामिल प्रधानमंत्री नरेंद्` || `Black & White with Anjana Om Kashyap LIVE: Pm Modi Foreign Tour | India | Pakistan | Russia | Israel`
  - `ev_modi_tour` (news18.com / aajtak.in): `PM मोदी 4 देशों की यात्रा पर रवाना, बोले- भारत की रणनीतिक और आर्थिक साझेदारी होगी मजबूत PM Modi News` || `Black & White with Anjana Om Kashyap LIVE: Pm Modi Foreign Tour | India | Pakistan | Russia | Israel`
  - `ev_modi_tour` (aajtak.in / aajtak.in): `पीएम नरेंद्र मोदी का विदेश दौरा और जी20 सम्मेलन प्रधानमंत्री नरेंद्र मोदी अपनी विदेश यात्रा के दौरान` || `Black & White with Anjana Om Kashyap LIVE: Pm Modi Foreign Tour | India | Pakistan | Russia | Israel`

## 6. Generated Visualizations

- `research\results\clustering_metrics_comparison.png`
- `research\results\clustering_temporal_ablation.png`
- `research\results\clustering_event_size_analysis.png`
