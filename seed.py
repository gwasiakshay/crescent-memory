import os
import json
import time
from openai import OpenAI
from supabase import create_client

openai = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
base_url="https://openrouter.ai/api/v1" 
)
supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

def embed(text: str) -> list[float]:
    response = openai.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

# 15 realistic Crescent Group documents
DOCUMENTS = [
    # --- Campaign Status (5) ---
    {
        "content": "Campaign: Zomato Monsoon Sale | Type: Performance (Meta + Google) | Status: LIVE | Period: 1–31 May 2026 | Budget: ₹18L | Spent to date: ₹6.2L | CTR: 3.4% (benchmark 2.1%) | ROAS: 4.1x | Lead gen target: 8,000 | Achieved: 3,210 | Next action: Scale top Meta ad sets by 20% — approved by client on 3 May.",
        "metadata": {"client": "Zomato", "doc_type": "campaign_status", "date": "2026-05-03", "team": "performance", "status": "live", "source_title": "Zomato Monsoon Sale — Campaign Status", "source_url": "https://crescent.internal/campaigns/zomato-monsoon"}
    },
    {
        "content": "Campaign: Mamaearth Q2 Awareness | Type: Influencer + YouTube Pre-roll | Status: IN REVIEW | Period: 15 Apr–15 May 2026 | Budget: ₹22L | Spent: ₹19.8L | Views: 4.1M | Avg view rate: 38% (target 30%) | Brand recall lift: +12% (Nielsen mid-survey) | Pending: Final creative sign-off for last two YouTube bumpers — client requested font change on 28 Apr, revision submitted 2 May, awaiting approval.",
        "metadata": {"client": "Mamaearth", "doc_type": "campaign_status", "date": "2026-05-02", "team": "content", "status": "in_review", "source_title": "Mamaearth Q2 Awareness — Campaign Status", "source_url": "https://crescent.internal/campaigns/mamaearth-q2"}
    },
    {
        "content": "Campaign: Noise x IPL Social Amplification | Type: Organic Social + Paid Boost | Status: COMPLETED | Period: 20 Mar–26 Apr 2026 | Budget: ₹9L | Total impressions: 28M | Engagement rate: 6.8% | Top post: Rishabh Pant unboxing reel — 2.1M views, 180K likes | Campaign wrap report submitted to client 30 Apr. Upsell conversation for Noise Diwali campaign initiated.",
        "metadata": {"client": "Noise", "doc_type": "campaign_status", "date": "2026-04-30", "team": "social", "status": "completed", "source_title": "Noise IPL Amplification — Wrap Report", "source_url": "https://crescent.internal/campaigns/noise-ipl"}
    },
    {
        "content": "Campaign: BoAt Festive Pre-launch | Type: SEO + Content Marketing | Status: PLANNING | Period: Jun–Jul 2026 | Budget: ₹12L (pending sign-off) | Scope: 40 long-form articles, 20 product comparison pages, technical SEO audit | Keyword clusters finalised. Content calendar draft shared with client 1 May. Awaiting budget approval from BoAt procurement — follow-up due 8 May.",
        "metadata": {"client": "BoAt", "doc_type": "campaign_status", "date": "2026-05-01", "team": "seo", "status": "planning", "source_title": "BoAt Festive Pre-launch — Planning Doc", "source_url": "https://crescent.internal/campaigns/boat-festive"}
    },
    {
        "content": "Campaign: Lenskart Vision Day | Type: Email + WhatsApp CRM | Status: LIVE | Period: 1–10 May 2026 | Budget: ₹4L | Segments targeted: 3 (lapsed buyers, cart abandoners, loyalty tier 1) | Emails sent: 210,000 | Open rate: 34% (industry avg 21%) | WhatsApp delivery rate: 97% | Conversions so far: 1,840 | Revenue attributed: ₹38L | Client flagged incorrect promo code in batch 2 email — corrected and resent 3 May.",
        "metadata": {"client": "Lenskart", "doc_type": "campaign_status", "date": "2026-05-03", "team": "crm", "status": "live", "source_title": "Lenskart Vision Day CRM Campaign", "source_url": "https://crescent.internal/campaigns/lenskart-vision-day"}
    },

    # --- Client Email Summaries (4) ---
    {
        "content": "Email thread summary — Mamaearth (Priya Nair, Brand Manager) | Date: 2 May 2026 | Subject: YouTube bumper revisions | Feedback: Client happy with overall campaign performance but flagged that the closing frame font (Gilroy Bold) feels 'too aggressive' for their tone. Requested switch to Nunito Regular. Also asked if we can add a 0.5s product hold at end. Revision due by 6 May. Tone was positive — mentioned they want to extend the campaign by 2 weeks if metrics hold.",
        "metadata": {"client": "Mamaearth", "doc_type": "client_email", "date": "2026-05-02", "team": "content", "status": "action_required", "source_title": "Mamaearth — Bumper Revision Request", "source_url": "https://crescent.internal/emails/mamaearth-bumper-revision"}
    },
    {
        "content": "Email thread summary — Zomato (Karan Mehta, Performance Lead) | Date: 3 May 2026 | Subject: Meta scale approval | Client approved 20% budget scale on top 3 Meta ad sets (Reel format, 18–34 demo, Mumbai + Bengaluru). Asked for daily spend report via WhatsApp from 4 May onwards. Also flagged that competitor Swiggy is running aggressive OOH in Delhi — wants to know if we can activate a quick Google Display burst in Delhi NCR with ₹1.5L incremental budget. Awaiting internal capacity check.",
        "metadata": {"client": "Zomato", "doc_type": "client_email", "date": "2026-05-03", "team": "performance", "status": "action_required", "source_title": "Zomato — Meta Scale + Delhi Burst Request", "source_url": "https://crescent.internal/emails/zomato-scale-approval"}
    },
    {
        "content": "Email thread summary — Noise (Sahil Arora, Digital Head) | Date: 30 Apr 2026 | Subject: IPL wrap + Diwali brief | Client extremely satisfied with IPL campaign results, specifically called out the Rishabh Pant reel as exceeding expectations. Shared preliminary Diwali 2026 brief: ₹25L budget, focus on ColorFit Pro 6 launch, wants micro-influencer heavy strategy (100+ creators), campaign window Oct 1–Nov 5. Asked Crescent to submit a strategy deck by 20 May.",
        "metadata": {"client": "Noise", "doc_type": "client_email", "date": "2026-04-30", "team": "social", "status": "brief_received", "source_title": "Noise — Diwali 2026 Brief Email", "source_url": "https://crescent.internal/emails/noise-diwali-brief"}
    },
    {
        "content": "Email thread summary — BoAt (Ritika Sood, Marketing Ops) | Date: 1 May 2026 | Subject: Budget approval delay | Ritika flagged that BoAt's procurement freeze (company-wide cost review) is delaying the ₹12L sign-off for the Festive Pre-launch SEO campaign. Estimated delay: 2–3 weeks. She confirmed scope is approved and team is enthusiastic — purely a finance process issue. Suggested Crescent begin keyword research and content briefing on a goodwill basis. Internal decision pending — flagged to Aman.",
        "metadata": {"client": "BoAt", "doc_type": "client_email", "date": "2026-05-01", "team": "seo", "status": "blocked", "source_title": "BoAt — Budget Approval Delay", "source_url": "https://crescent.internal/emails/boat-budget-delay"}
    },

    # --- Weekly Standups (3) ---
    {
        "content": "Weekly Standup — Performance Team | Week of 28 Apr–2 May 2026 | Done: Zomato Meta ad sets restructured and live, Lenskart WhatsApp sequence QA completed, Google UAC campaign for new client Cult.fit onboarded. Doing: Zomato Delhi Display burst scoping, Lenskart post-campaign attribution report. Blockers: Google Ads API access for Cult.fit delayed — waiting on client to grant MCC access, estimated 3 more days. Team capacity at 90% — may need to push Cult.fit onboarding timeline by 1 week.",
        "metadata": {"client": "internal", "doc_type": "standup", "date": "2026-05-02", "team": "performance", "status": "active", "source_title": "Performance Team Standup — W/E 2 May", "source_url": "https://crescent.internal/standups/performance-2may"}
    },
    {
        "content": "Weekly Standup — Content & Social Team | Week of 28 Apr–2 May 2026 | Done: Noise IPL wrap report delivered, Mamaearth bumper video revision submitted. Doing: Noise Diwali strategy deck (due 20 May), BoAt festive content calendar draft. Blockers: Mamaearth revision still awaiting client approval — holding up final invoice. Freelancer bandwidth tight for May — Arjun (video editor) booked till 12 May. New UGC brief from Lenskart came in unexpectedly, need to find a content resource by EOW.",
        "metadata": {"client": "internal", "doc_type": "standup", "date": "2026-05-02", "team": "content", "status": "active", "source_title": "Content & Social Standup — W/E 2 May", "source_url": "https://crescent.internal/standups/content-2may"}
    },
    {
        "content": "Weekly Standup — SEO & CRM Team | Week of 28 Apr–2 May 2026 | Done: Lenskart Vision Day email sequences live, BoAt keyword cluster research completed. Doing: Lenskart conversion tracking audit, BoAt content brief templates. Blockers: BoAt budget freeze means no formal kick-off yet — team in holding pattern. Lenskart promo code issue resolved but caused ~200 unsubscribes, client informed. Tool issue: SEMrush account seats maxed out — need one additional seat, estimated ₹8K/month, approval requested from Aman.",
        "metadata": {"client": "internal", "doc_type": "standup", "date": "2026-05-02", "team": "seo_crm", "status": "active", "source_title": "SEO & CRM Standup — W/E 2 May", "source_url": "https://crescent.internal/standups/seo-crm-2may"}
    },

    # --- Project Briefs (2) ---
    {
        "content": "Project Brief — Cult.fit Q2 Performance Campaign | Prepared by: Crescent Performance Team | Date: 29 Apr 2026 | Objective: Drive app installs and trial class bookings across 8 cities | Channels: Google UAC, Meta App Campaigns, YouTube TrueView | Budget: ₹30L over 10 weeks | KPIs: 50,000 app installs at <₹60 CPI, 8,000 trial bookings | Target audience: 22–40, fitness-interested, Tier 1 cities | Creative requirements: 6 video assets (15s + 30s), 10 static banners | Dependencies: MCC access (pending), app event tracking setup (in progress with client dev team).",
        "metadata": {"client": "Cult.fit", "doc_type": "project_brief", "date": "2026-04-29", "team": "performance", "status": "onboarding", "source_title": "Cult.fit Q2 Performance Brief", "source_url": "https://crescent.internal/briefs/cultfit-q2"}
    },
    {
        "content": "Project Brief — Noise Diwali 2026 Influencer Campaign | Prepared by: Crescent Social Team | Date: 3 May 2026 | Objective: Drive awareness and sales for ColorFit Pro 6 launch via micro-influencer network | Budget: ₹25L | Timeline: Oct 1–Nov 5 2026 | Strategy: 100+ micro-influencers (50K–500K followers), fitness + lifestyle + tech niches, mix of reels and YouTube Shorts | Deliverables: 120 pieces of content minimum | Seeding plan: 80 units to be dispatched by Sep 15 | Approval milestones: Strategy deck due 20 May, influencer shortlist due 1 Jun, content calendar due 15 Jun.",
        "metadata": {"client": "Noise", "doc_type": "project_brief", "date": "2026-05-03", "team": "social", "status": "planning", "source_title": "Noise Diwali 2026 — Influencer Brief", "source_url": "https://crescent.internal/briefs/noise-diwali"}
    },
]

def seed():
    print(f"Seeding {len(DOCUMENTS)} documents...\n")
    for i, doc in enumerate(DOCUMENTS):
        title = doc["metadata"]["source_title"]
        print(f"[{i+1}/{len(DOCUMENTS)}] Embedding: {title}")
        
        embedding = embed(doc["content"])
        
        supabase.table("documents").insert({
            "content": doc["content"],
            "embedding": embedding,
            "metadata": doc["metadata"]
        }).execute()
        
        time.sleep(0.3)  # avoid rate limit on free OpenAI tier
    
    print(f"\nDone. {len(DOCUMENTS)} documents inserted.")

if __name__ == "__main__":
    seed()


