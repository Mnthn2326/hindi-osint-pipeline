"""Deterministic multi-day Hindi OSINT demo seeder for live review & fallback.

Populates raw_posts, events, event_post_map, entities, event_entities, and
event_entity_impact with realistic multi-outlet Hindi articles (including a
persistent high-drift outlier outlet), then runs consensus.aggregate.process_batch()
to compute Sacred Consensus, narrative drift, and source quarantine profiles.

Usage:
    python -m db.demo_seed
"""

import hashlib
import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List

from sqlalchemy.exc import SQLAlchemyError

from consensus.aggregate import process_batch as run_consensus
from db.models import (
    Base,
    Entity,
    Event,
    EventEntity,
    EventEntityConsensus,
    EventEntityImpact,
    EventPostMap,
    ImpactLabel,
    RawPost,
    SessionLocal,
    SourceProfile,
    engine,
)
from ingestion.common import normalize_outlet_identity

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


def build_demo_dataset() -> List[Dict[str, Any]]:
    """Return 6 chronological multi-outlet Hindi events for demo & testing."""
    base_time = datetime(2026, 11, 20, 9, 0, 0)
    return [
        {
            "offset_days": 0,
            "representative_text": "आरबीआई की मौद्रिक नीति समिति ने रेपो रेट को 6.50% पर स्थिर रखने का फैसला किया।",
            "entities": [
                {"canonical_name": "Reserve Bank of India", "entity_type": "Institution", "aliases": ["आरबीआई", "RBI"]},
                {"canonical_name": "Banking Sector", "entity_type": "Sector", "aliases": ["बैंकिंग", "बैंक"]},
            ],
            "articles": [
                {
                    "source_id": "https://www.bbc.com/hindi/demo-rbi-1",
                    "text": "आरबीआई की मौद्रिक नीति समिति ने रेपो रेट स्थिर रखा। बैंकिंग प्रणाली में तरलता सामान्य बनी हुई है।",
                    "impacts": {"Reserve Bank of India": ("neutral", 0.89), "Banking Sector": ("neutral", 0.82)},
                },
                {
                    "source_id": "https://www.amarujala.com/demo-rbi-1",
                    "text": "आरबीआई ने ब्याज दरों में कोई बदलाव नहीं किया। बैंकिंग शेयरों में मिलाजुला कारोबार देखा गया।",
                    "impacts": {"Reserve Bank of India": ("neutral", 0.85), "Banking Sector": ("neutral", 0.78)},
                },
                {
                    "source_id": "https://hindi.news18.com/demo-rbi-1",
                    "text": "आरबीआई के फैसले से कर्ज की ईएमआई में बदलाव नहीं होगा। बैंकिंग विशेषज्ञों ने इसे संतुलित कदम बताया।",
                    "impacts": {"Reserve Bank of India": ("neutral", 0.84), "Banking Sector": ("positive", 0.72)},
                },
                {
                    "source_id": "https://viral-spin.example.com/demo-rbi-1",
                    "text": "ब्रेकिंग: आरबीआई के इस फैसले से बैंकिंग सेक्टर में भारी संकट और नकदी की कमी का खतरा!",
                    "impacts": {"Reserve Bank of India": ("negative", 0.96), "Banking Sector": ("negative", 0.95)},
                },
            ],
        },
        {
            "offset_days": 1,
            "representative_text": "तिमाही नतीजों के बाद सरकारी और निजी बैंकों के मुनाफे में मजबूत उछाल दर्ज किया गया।",
            "entities": [
                {"canonical_name": "Banking Sector", "entity_type": "Sector", "aliases": ["बैंकिंग", "बैंक"]},
                {"canonical_name": "Nifty 50", "entity_type": "Index", "aliases": ["निफ्टी", "Nifty 50"]},
            ],
            "articles": [
                {
                    "source_id": "https://www.bbc.com/hindi/demo-bank-2",
                    "text": "बैंकिंग सेक्टर के एनपीए में गिरावट से मुनाफा बढ़ा। निफ्टी में भी मजबूती देखने को मिली।",
                    "impacts": {"Banking Sector": ("positive", 0.90), "Nifty 50": ("positive", 0.86)},
                },
                {
                    "source_id": "https://www.aajtak.in/demo-bank-2",
                    "text": "बैंकिंग शेयरों की तेजी ने निफ्टी को नए स्तर पर पहुंचाया। निवेशकों का भरोसा बढ़ा है।",
                    "impacts": {"Banking Sector": ("positive", 0.87), "Nifty 50": ("positive", 0.85)},
                },
                {
                    "source_id": "https://viral-spin.example.com/demo-bank-2",
                    "text": "बैंकिंग सेक्टर में अंदरूनी घोटाले की आशंका से निफ्टी कभी भी धड़ाम हो सकता है!",
                    "impacts": {"Banking Sector": ("negative", 0.95), "Nifty 50": ("negative", 0.94)},
                },
            ],
        },
        {
            "offset_days": 2,
            "representative_text": "विदेशी निवेशकों की खरीदारी से निफ्टी 50 और घरेलू बाजार में लगातार दूसरे दिन बढ़त रही।",
            "entities": [
                {"canonical_name": "Nifty 50", "entity_type": "Index", "aliases": ["निफ्टी", "Nifty 50"]},
                {"canonical_name": "USD/INR", "entity_type": "Currency", "aliases": ["रुपया", "USD/INR"]},
            ],
            "articles": [
                {
                    "source_id": "https://www.amarujala.com/demo-nifty-3",
                    "text": "निफ्टी 50 आज 180 अंक चढ़कर बंद हुआ। डॉलर के मुकाबले रुपया भी मजबूत हुआ है।",
                    "impacts": {"Nifty 50": ("positive", 0.88), "USD/INR": ("positive", 0.80)},
                },
                {
                    "source_id": "https://hindi.news18.com/demo-nifty-3",
                    "text": "निफ्टी में आईटी और बैंकिंग शेयरों से बढ़त मिली। रुपया स्थिर से मजबूत स्तर पर रहा।",
                    "impacts": {"Nifty 50": ("positive", 0.86), "USD/INR": ("positive", 0.77)},
                },
                {
                    "source_id": "https://viral-spin.example.com/demo-nifty-3",
                    "text": "निफ्टी की यह तेजी सिर्फ जाल है, रुपया ऐतिहासिक पतन की ओर बढ़ रहा है!",
                    "impacts": {"Nifty 50": ("negative", 0.97), "USD/INR": ("negative", 0.96)},
                },
            ],
        },
        {
            "offset_days": 3,
            "representative_text": "कच्चे तेल की कीमतों में उछाल के कारण भारतीय रुपये पर दबाव बढ़ा।",
            "entities": [
                {"canonical_name": "USD/INR", "entity_type": "Currency", "aliases": ["रुपया", "USD/INR"]},
                {"canonical_name": "Reserve Bank of India", "entity_type": "Institution", "aliases": ["आरबीआई", "RBI"]},
            ],
            "articles": [
                {
                    "source_id": "https://www.bbc.com/hindi/demo-inr-4",
                    "text": "कच्चा तेल महंगा होने से रुपया कमजोर हुआ। आरबीआई ने विदेशी मुद्रा भंडार से स्थिति संभाली।",
                    "impacts": {"USD/INR": ("negative", 0.83), "Reserve Bank of India": ("neutral", 0.79)},
                },
                {
                    "source_id": "https://www.aajtak.in/demo-inr-4",
                    "text": "डॉलर की मांग बढ़ने से रुपया फिसला। आरबीआई लगातार बाजार की निगरानी कर रहा है।",
                    "impacts": {"USD/INR": ("negative", 0.81), "Reserve Bank of India": ("neutral", 0.80)},
                },
                {
                    "source_id": "https://viral-spin.example.com/demo-inr-4",
                    "text": "रुपया पूरी तरह क्रैश होने वाला है और आरबीआई के पास कोई विकल्प नहीं बचा!",
                    "impacts": {"USD/INR": ("negative", 0.98), "Reserve Bank of India": ("negative", 0.97)},
                },
            ],
        },
        {
            "offset_days": 4,
            "representative_text": "सरकार ने रबी फसलों के न्यूनतम समर्थन मूल्य (एमएसपी) में बढ़ोतरी को मंजूरी दी।",
            "entities": [
                {"canonical_name": "Farmers", "entity_type": "Social Group", "aliases": ["किसान", "Farmers"]},
                {"canonical_name": "CPI Inflation", "entity_type": "Macro Indicator", "aliases": ["महंगाई", "CPI"]},
            ],
            "articles": [
                {
                    "source_id": "https://www.amarujala.com/demo-msp-5",
                    "text": "एमएसपी बढ़ने से किसानों की आय में सुधार की उम्मीद है। महंगाई पर इसका असर सीमित रहने का अनुमान है।",
                    "impacts": {"Farmers": ("positive", 0.89), "CPI Inflation": ("neutral", 0.75)},
                },
                {
                    "source_id": "https://hindi.news18.com/demo-msp-5",
                    "text": "किसानों ने एमएसपी बढ़ोतरी का स्वागत किया। खुदरा महंगाई पर नजर बनी हुई है।",
                    "impacts": {"Farmers": ("positive", 0.86), "CPI Inflation": ("neutral", 0.72)},
                },
                {
                    "source_id": "https://viral-spin.example.com/demo-msp-5",
                    "text": "एमएसपी के नाम पर किसानों के साथ बड़ा धोखा, महंगाई आसमान छूने वाली है!",
                    "impacts": {"Farmers": ("negative", 0.95), "CPI Inflation": ("negative", 0.94)},
                },
            ],
        },
        {
            "offset_days": 5,
            "representative_text": "आरबीआई ने डिजिटल भुगतान सुरक्षा के नए दिशानिर्देश जारी किए, जिससे बैंकों का अनुपालन मजबूत होगा।",
            "entities": [
                {"canonical_name": "Reserve Bank of India", "entity_type": "Institution", "aliases": ["आरबीआई", "RBI"]},
                {"canonical_name": "Banking Sector", "entity_type": "Sector", "aliases": ["बैंकिंग", "बैंक"]},
            ],
            "articles": [
                {
                    "source_id": "https://www.bbc.com/hindi/demo-sec-6",
                    "text": "आरबीआई के नए नियमों से डिजिटल बैंकिंग अधिक सुरक्षित होगी। ग्राहकों का विश्वास बढ़ेगा।",
                    "impacts": {"Reserve Bank of India": ("positive", 0.88), "Banking Sector": ("positive", 0.85)},
                },
                {
                    "source_id": "https://www.aajtak.in/demo-sec-6",
                    "text": "आरबीआई के सुरक्षा कदमों से बैंकिंग धोखाधड़ी पर लगाम लगेगी।",
                    "impacts": {"Reserve Bank of India": ("positive", 0.86), "Banking Sector": ("positive", 0.83)},
                },
                {
                    "source_id": "https://viral-spin.example.com/demo-sec-6",
                    "text": "आरबीआई के नए नियम से कल से सभी बैंकिंग ऐप बंद होने का खतरा!",
                    "impacts": {"Reserve Bank of India": ("negative", 0.97), "Banking Sector": ("negative", 0.96)},
                },
            ],
        },
    ]


def seed_demo() -> None:
    """Populate Postgres with the deterministic demo dataset and run consensus."""
    Base.metadata.create_all(bind=engine)
    dataset = build_demo_dataset()
    base_time = datetime(2026, 11, 20, 9, 0, 0)

    session = SessionLocal()
    try:
        logger.info("Clearing existing demo/pipeline rows for clean demo seed...")
        session.query(SourceProfile).delete()
        session.query(EventEntityConsensus).delete()
        session.query(EventEntityImpact).delete()
        session.query(EventEntity).delete()
        session.query(EventPostMap).delete()
        session.query(Event).delete()
        session.query(RawPost).delete()
        session.commit()

        entity_cache: Dict[str, Entity] = {}
        for ev_data in dataset:
            ts = base_time + timedelta(days=ev_data["offset_days"])
            event = Event(representative_text=ev_data["representative_text"], created_at=ts)
            session.add(event)
            session.flush()

            for ent_def in ev_data["entities"]:
                cname = ent_def["canonical_name"]
                if cname not in entity_cache:
                    ent = session.query(Entity).filter(Entity.canonical_name == cname).first()
                    if not ent:
                        ent = Entity(
                            canonical_name=cname,
                            entity_type=ent_def["entity_type"],
                            aliases=ent_def["aliases"],
                        )
                        session.add(ent)
                        session.flush()
                    entity_cache[cname] = ent

                session.add(EventEntity(event_id=event.event_id, entity_id=entity_cache[cname].entity_id))

            for art in ev_data["articles"]:
                txt = art["text"]
                c_hash = hashlib.sha256(art["source_id"].encode("utf-8")).hexdigest()
                t_hash = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                outlet = normalize_outlet_identity(art["source_id"])
                post = RawPost(
                    source_id=art["source_id"],
                    outlet=outlet,
                    source_type="news",
                    raw_text=txt,
                    cleaned_text=txt,
                    cleaned_text_hash=t_hash,
                    status="kept",
                    published_at=ts,
                    content_hash=c_hash,
                )
                session.add(post)
                session.flush()
                session.add(EventPostMap(event_id=event.event_id, post_id=post.post_id, similarity_score=0.92))

                for cname, (lbl_str, conf) in art["impacts"].items():
                    session.add(
                        EventEntityImpact(
                            event_id=event.event_id,
                            entity_id=entity_cache[cname].entity_id,
                            source_id=art["source_id"],
                            post_id=post.post_id,
                            outlet=outlet,
                            impact_label=ImpactLabel[lbl_str],
                            confidence=conf,
                            context_mode="seed",
                        )
                    )

        session.commit()
        logger.info("Seeded %d demo events successfully.", len(dataset))
    except SQLAlchemyError as exc:
        session.rollback()
        logger.error("Failed to seed demo dataset: %s", exc)
        raise
    finally:
        session.close()

    run_consensus()


if __name__ == "__main__":
    seed_demo()
