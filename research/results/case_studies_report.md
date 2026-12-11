# Real-World Hindi OSINT Case Study Analysis Report

> **Methodological Caution:** Reported impacts measure outlet-level media framing rather than verified objective ground truth. High disagreement indicates legitimate multi-perspective coverage or unresolved debate, not misinformation.

- **Corpus Scope:** 3 real-world events encompassing **24 real Hindi/code-mixed articles**.

## Case Study 2: US Fed Rate Hike, Indian IT Equities & Gold Divergence (Dec 7–10)

- **Domain:** Macroeconomics & Financial Markets | **Articles:** 7 | **Participating Outlets:** `{"aajtak.in": 3, "indiatv.in": 1, "jagran.com": 1, "navbharatlive.com": 2}`
- **Dictionary-Extracted Entities (`entity_dict.json`):** `['Gold', 'IT Sector', 'India', 'Nifty 50', 'Repo Rate', 'Reserve Bank of India', 'Sensex', 'United States']` | **OOV Entities (Preserved by Case Audit):** `[]`
- **Lexicon Rule vs. Annotated Framing Agreement:** `0.6000`
- **Situation Criticality Index (Final):** `SCI = 0.4333` (`STABLE`)

### Sacred Consensus vs. Unweighted Aggregation

| Target Entity | Unweighted Label (Raw Votes) | Unweighted Score | Unweighted D | Sacred Label (Outlets Collapsed) | Sacred Score | Sacred D |
|---|---|---:|---:|---|---:|---:|
| `IT Sector` | `negative` (3 arts) | -0.8600 | 0.0000 | `negative` (3 outlets) | -0.8600 | 0.0000 |
| `Gold` | `negative` (3 arts) | -0.0100 | 1.0000 | `mixed` (3 outlets) | -0.0100 | 1.0000 |
| `Sensex` | `negative` (4 arts) | -0.4075 | 0.6309 | `negative` (3 outlets) | -0.5433 | 0.5794 |

### Preserved Minority & Contradictory Evidence

- **`Gold` (`indiatv.in` / `fcf6fe90ab`)** reported `neutral` (diverging from majority `positive`): "US Fed Rate Hike: अमेरिकी फेडरल रिजर्व ने ब्याज दरें क्यों बढ़ाईं, इसका भारत पर क्या होगा असर, सोने के दाम - India TV Hindi US Fed Rate Hike: अमेरिकी फेडरल रिजर्व ने ब्याज दरें क्यों बढ़ाईं, इसका भारत पर क्या होगा असर, सोने के दाम India TV Hindi"
- **`Gold` (`aajtak.in` / `33587ce5b8`)** reported `negative` (diverging from majority `positive`): "US से आई ऐसी खबर, झटके में सोना इतना सस्ता, चांदी में ₹1600 की गिरावट Gold-Silver Cheaper After Fed Rate Hike: सोना-चांदी और भी सस्ते हो गए हैं."
- **`Sensex` (`aajtak.in` / `339108459d`)** reported `negative` (diverging from majority `neutral`): "फिर सहमा भारतीय शेयर बाजार, IT स्टॉक धड़ाम US Fed Rate Hike Impact: अमेरिका में फेडरल रिजर्व ने बड़ा फैसला लिया है और पॉलिसी रेट में तगड़ी बढ़ोतरी कर दी है."
- **`Sensex` (`jagran.com` / `1cf86bfcd4`)** reported `negative` (diverging from majority `neutral`): "Share Market Closed: शेयर बाजार धड़ाम, IT शेयरों में बिकावली; निफ्टी 25750 के नीचे बंद - Jagran Share Market Closed: शेयर बाजार धड़ाम, IT शेयरों में बिकावली; निफ्टी 25750 के नीचे बंद Jagran"

### Post-Event Source Trust Evolution

- `aajtak.in`: trust `0.5192` (`watchlist`, $\Delta = +0.0192$, claims=3, drifts=1)
- `indiatv.in`: trust `0.5735` (`watchlist`, $\Delta = +0.0735$, claims=1, drifts=0)
- `jagran.com`: trust `0.5520` (`watchlist`, $\Delta = +0.0520$, claims=2, drifts=0)
- `navbharatlive.com`: trust `0.5043` (`watchlist`, $\Delta = +0.0043$, claims=3, drifts=1)

### Missing Sources & Collection Limitations

- Missing perspective: US Federal Reserve FOMC official statement (federalreserve.gov)
- Missing perspective: Indian financial dailies (Moneycontrol, Mint, Economic Times Hindi/English)
- Missing perspective: MCX & NSE end-of-day institutional flow disclosures
- Collection limitation: Google News RSS wrapper items (`8a6391e23e`, `fcf6fe90ab`, `ebce62dad4`, `1cf86bfcd4`) provided headlines without full body paragraphs.

## Case Study 1: PM Modi's 4-Nation Diplomatic Tour & Canada Visit (Dec 8–10)

- **Domain:** Diplomatic & Foreign Policy | **Articles:** 10 | **Participating Outlets:** `{"aajtak.in": 4, "abplive.com": 2, "bbc.com": 1, "news18.com": 3}`
- **Dictionary-Extracted Entities (`entity_dict.json`):** `['Agriculture Sector', 'Auto Sector', 'Bihar', 'China', 'Delhi', 'Energy Sector', 'Exporters', 'Gujarat', 'IT Sector', 'India', 'Ministry of Commerce and Industry', 'Ministry of External Affairs', 'Pakistan', 'Parliament of India', 'Pharma Sector', "Prime Minister's Office", 'Punjab', 'Renewable Energy', 'Russia', 'Semiconductors and Electronics', 'Supreme Court of India', 'United States', 'West Bengal']` | **OOV Entities (Preserved by Case Audit):** `['Narendra Modi']`
- **Lexicon Rule vs. Annotated Framing Agreement:** `0.7000`
- **Situation Criticality Index (Final):** `SCI = 0.1431` (`STABLE`)

### Sacred Consensus vs. Unweighted Aggregation

| Target Entity | Unweighted Label (Raw Votes) | Unweighted Score | Unweighted D | Sacred Label (Outlets Collapsed) | Sacred Score | Sacred D |
|---|---|---:|---:|---|---:|---:|
| `India` | `positive` (10 arts) | +0.5840 | 0.5560 | `positive` (4 outlets) | +0.6289 | 0.5119 |
| `Narendra Modi` | `positive` (10 arts) | +0.4270 | 0.7298 | `positive` (4 outlets) | +0.4315 | 0.5119 |

### Preserved Minority & Contradictory Evidence

- **`India` (`news18.com` / `16f6ce19d5`)** reported `neutral` (diverging from majority `positive`): "धमकियों के बीच PM मोदी जाएंगे कनाडा; विदेश मंत्रालय ने कहा- मेजबान देश को उठानी होगी सुरक्षा की जिम्मेदारी पीएम मोदी 11 दिसंबर को टोरंटो पहुंचेंगे."
- **`India` (`bbc.com` / `441f7089ec`)** reported `neutral` (diverging from majority `positive`): "कनाडा यात्रा के दौरान टोरंटो में पीएम मोदी प्रवासी भारतीय समुदाय से मुलाक़ात करेंगे."
- **`India` (`aajtak.in` / `4dfbf9a475`)** reported `neutral` (diverging from majority `positive`): "Black & White with Anjana Om Kashyap LIVE: Pm Modi Foreign Tour | India | Pakistan | Russia | Israel Black & White with Anjana Om Kashyap LIVE: Pm Modi Foreign Tour | India | Pakistan | Russia | Israel Black and White में पाकिस्तान को G20 में न्योता नहीं मिलने और ट्रंप से दोस्ती के दावों पर चर्चा होगी."
- **`Narendra Modi` (`news18.com` / `16f6ce19d5`)** reported `negative` (diverging from majority `positive`): "धमकियों के बीच PM मोदी जाएंगे कनाडा; विदेश मंत्रालय ने कहा- मेजबान देश को उठानी होगी सुरक्षा की जिम्मेदारी पीएम मोदी 11 दिसंबर को टोरंटो पहुंचेंगे."
- **`Narendra Modi` (`bbc.com` / `441f7089ec`)** reported `negative` (diverging from majority `positive`): "पीएम मोदी की टोरंटो रैली में कनाडा के प्रधानमंत्री मार्क कार्नी नहीं होंगे शामिल प्रधानमंत्री नरेंद्र मोदी 10 से 17 दिसंबर के बीच चेक गणराज्य, कनाडा, अमेरिका और बेल्जियम जाएंगे."
- **`Narendra Modi` (`aajtak.in` / `4dfbf9a475`)** reported `neutral` (diverging from majority `positive`): "Black & White with Anjana Om Kashyap LIVE: Pm Modi Foreign Tour | India | Pakistan | Russia | Israel Black & White with Anjana Om Kashyap LIVE: Pm Modi Foreign Tour | India | Pakistan | Russia | Israel Black and White में पाकिस्तान को G20 में न्योता नहीं मिलने और ट्रंप से दोस्ती के दावों पर चर्चा होगी."

### Post-Event Source Trust Evolution

- `aajtak.in`: trust `0.5486` (`watchlist`, $\Delta = +0.0294$, claims=5, drifts=1)
- `abplive.com`: trust `0.5312` (`watchlist`, $\Delta = +0.0312$, claims=2, drifts=0)
- `bbc.com`: trust `0.4528` (`watchlist`, $\Delta = -0.0472$, claims=2, drifts=1)
- `news18.com`: trust `0.5282` (`watchlist`, $\Delta = +0.0282$, claims=2, drifts=0)

### Missing Sources & Collection Limitations

- Missing perspective: Ministry of External Affairs (mea.gov.in) official briefing text
- Missing perspective: Canadian domestic press (e.g., Globe and Mail / CBC) on Toronto event & Mark Carney absence
- Missing perspective: Czech & Belgian official diplomatic readouts
- Collection limitation: RSS feeds omitted full video audio from Aaj Tak's live show (`4dfbf9a475`); only YouTube description metadata was captured.

## Case Study 3: Ex-Minister Laljit Singh Bhullar Jail Suicide & Judicial Probe (Dec 10)

- **Domain:** Politics, Law & Governance Accountability | **Articles:** 7 | **Participating Outlets:** `{"aajtak.in": 2, "amarujala.com": 1, "bbc.com": 1, "ndtv.com": 1, "news18.com": 2}`
- **Dictionary-Extracted Entities (`entity_dict.json`):** `['Aam Aadmi Party', 'Healthcare Sector', 'Punjab', 'Union Cabinet']` | **OOV Entities (Preserved by Case Audit):** `[]`
- **Lexicon Rule vs. Annotated Framing Agreement:** `0.5833`
- **Situation Criticality Index (Final):** `SCI = 0.4700` (`STABLE`)

### Sacred Consensus vs. Unweighted Aggregation

| Target Entity | Unweighted Label (Raw Votes) | Unweighted Score | Unweighted D | Sacred Label (Outlets Collapsed) | Sacred Score | Sacred D |
|---|---|---:|---:|---|---:|---:|
| `Aam Aadmi Party` | `negative` (5 arts) | -0.6320 | 0.4555 | `negative` (4 outlets) | -0.7888 | 0.0000 |
| `Punjab` | `negative` (7 arts) | -0.4629 | 0.6216 | `negative` (5 outlets) | -0.6093 | 0.5119 |

### Preserved Minority & Contradictory Evidence

- **`Aam Aadmi Party` (`news18.com` / `dd2b4e4e80`)** reported `neutral` (diverging from majority `negative`): "पंजाब के पूर्व मंत्री लालजीत सिंह भुल्लर ने की खुदकुशी, CM भगवंत मान ने जताया दुख पंजाब के पूर्व कैबि‍नेट मंत्री और आम आदमी पार्टी के वर‍िष्‍ठ नेता लालजीत सिंह भुल्लर का अमृतसर सेंट्रल जेल में निधन हो गया है."
- **`Punjab` (`amarujala.com` / `8787f56606`)** reported `neutral` (diverging from majority `negative`): "लालजीत सिंह भुल्लर मौत मामला: पंजाब सरकार का बड़ा फैसला, सिटिंग जज को सौंपी जांच पूर्व मंत्री लालजीत सिंह भुल्लर की मौत का मामला अब एक नए मोड़ पर पहुंच गया है।"
- **`Punjab` (`news18.com` / `dd2b4e4e80`)** reported `neutral` (diverging from majority `negative`): "पंजाब के पूर्व मंत्री लालजीत सिंह भुल्लर ने की खुदकुशी, CM भगवंत मान ने जताया दुख पंजाब के पूर्व कैबि‍नेट मंत्री और आम आदमी पार्टी के वर‍िष्‍ठ नेता लालजीत सिंह भुल्लर का अमृतसर सेंट्रल जेल में निधन हो गया है."
- **`Punjab` (`ndtv.com` / `176d56f115`)** reported `neutral` (diverging from majority `negative`): "लालजीत भुल्लर सुसाइड केस में बड़ा अपडेट, पंजाब सरकार ने सिटिंग जज को सौंपी न्यायिक जांच लालजीत सिंह भुल्लर के मामले की जांच में सरकार ने बड़ा कदम उठाया है."

### Post-Event Source Trust Evolution

- `aajtak.in`: trust `0.5966` (`watchlist`, $\Delta = +0.0480$, claims=7, drifts=1)
- `amarujala.com`: trust `0.5211` (`watchlist`, $\Delta = +0.0211$, claims=2, drifts=0)
- `bbc.com`: trust `0.5108` (`watchlist`, $\Delta = +0.0580$, claims=4, drifts=1)
- `ndtv.com`: trust `0.4836` (`watchlist`, $\Delta = -0.0164$, claims=1, drifts=0)
- `news18.com`: trust `0.5832` (`watchlist`, $\Delta = +0.0550$, claims=4, drifts=0)

### Missing Sources & Collection Limitations

- Missing perspective: Punjab Government official Home Department judicial inquiry notification
- Missing perspective: Amritsar Central Jail official magistrate inquest report
- Missing perspective: Formal press statements from opposition parties (INC, SAD, BJP Punjab)
- Collection limitation: BBC Hindi (`c7441688a1`) and NDTV (`176d56f115`) RSS snippets captured lead summary paragraphs only; full interview transcripts with family members were truncated at RSS feed limits.

## Generated Visualizations

- `research\results\case_study_event_timelines.png`
- `research\results\case_study_outlet_impacts.png`
- `research\results\case_study_disagreement_over_time.png`
- `research\results\case_study_trust_evolution.png`
